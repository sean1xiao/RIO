import asyncio
import base64
import io
import json
import socket
from typing import Optional

import numpy as np
import websockets
from PIL import Image

from pr2.llm_client import LLM
from pr2.models import LLMInterface
from pr2.motion_generator import ActionName, action_register
from pr2.pathcfg import DataPath, load_config

"""
This script implements a unified WebSocket server that integrates image collection,
VLM-based query processing, and robotic action execution. It is designed to serve
as an interface between Aelos hardware (e.g., camera or control modules) and a VLM model, 
while also managing a predefined set of robot actions.

Overview:
1. Image Acquisition:
   - Endpoint: /CAMupload
   - Function: Receives image data sent in Base64-encoded chunks.
   - Process: Reconstructs the image using PIL, encodes it to PNG, and stores it as
     the latest observation (LATEST_OBS) for subsequent processing.

2. Query Processing:
   - Endpoint: /Query (with optional strategy, e.g., /Query/select_action)
   - Function: Receives textual queries from a client.
   - Process: Uses a customizable strategy (default or action-based) to generate a
     response with the LLM. The strategy can leverage the latest observation if provided.

3. Robotic Action Integration:
   - Action Database: Predefined actions are loaded from pr2.motion_generator.
   - Strategies: 
       • default_strategy: Responds with a plain text answer from the VLM.
       • select_action_strategy: Uses the VLM to select a robot action from the action
         database and returns the action name.
   - Customization: Strategies can be modified or extended to suit specific robotic
     behaviors or additional processing needs.

Workflow:
- Image Upload:
  a. Connect to the '/CAMupload' endpoint.
  b. Transmit the image in Base64-encoded chunks. A 'file_ext' metadata message
     (though optional for PIL) can precede the image data.
  c. Signal the end of the upload with a 'file_chunk_end' message.
  d. The server reconstructs the image, encodes it to PNG format, and updates the
     global variable LATEST_OBS.

- Query Handling:
  a. Connect to the '/Query' endpoint. Optionally, append a strategy name (e.g.,
     '/Query/select_action') to use a specific processing method.
  b. The server receives a text query from the client.
  c. It selects the appropriate strategy from STRATEGY_DICT. If no valid strategy is
     provided, the default strategy is used.
  d. The LLMInterface processes the query (and the latest observation, if available)
     to generate a response, which is then sent back to the client.

- Server Initialization:
  a. The VLM model is loaded using a configuration file located at
     "{DataPath.llm}/default_model_cfg.yaml".
  b. An LLMInterface is created with auto chain-of-thought (auto_cot) enabled and
     verbose mode active to provide detailed insights.
  c. The WebSocket server is started on all network interfaces (0.0.0.0) at port 6666.
  d. The server dynamically determines and prints the local IP address for client reference.

Usage:
- To start the server, run: "python tutorials/hardware/01_server_with_llm.py --no-sim".
    The server will print the local IP address and port number for client connections.
    "WebSocket server started on ws://10.1.101.153:6666"

- For a quick client test, run: "python tutorials/hardware/02_test_client.py"
    which will initialize a local client to send a plain text query, 
    text query with image, and an action query to the server

- For Aelos hardware test, after starting the server, on the hardware,
    copy the local IP address and port number into the client config ("/home/sunrise/bigai/model_config.yaml" under the "model" tag) on the hardware.
    1. To send plain text query, run the "tutorial_vlm_qa.py" with the "ACTION_STRATEGY = False".
        You can use hardware microphone to send the query. 
    2. To send action query, run the "tutorial_vlm_qa.py" with the "ACTION_STRATEGY = True".
    3. To send text query with image, run the "tutorial_vlm_qa_with_img.py" to send the text and image data to the server.

- Modify or extend the strategy functions (default_strategy and select_action_strategy)
  as needed to integrate further logic or custom responses.

Notes:
- The LLM interface is configured for enhanced debugging with auto_cot and verbose modes.
- The ACTION_DATABASE from pr2.motion_generator provides a set of predefined actions
  (e.g., FORWARD_1_STEP, BACK_2_STEP, etc.), which can be extended or modified.
- Handle exceptions gracefully; the server catches and logs connection issues and
  unexpected errors during execution.
"""

# Global variable to store the latest observation
LATEST_OBS = None

# Action list that this strategy allows the robot to execute
ACTION_DATABASE = action_register.action_database
ACTIONS = [
    ACTION_DATABASE[ActionName.FORWARD_1_STEP],
    ACTION_DATABASE[ActionName.BACK_2_STEP],
    ACTION_DATABASE[ActionName.LEFT_TURN_1S],
    ACTION_DATABASE[ActionName.RIGHT_TURN_1S],
    ACTION_DATABASE[ActionName.WAVE_HANDS],
]


# Customize your own strategy by replacing these `stategy` functions
def default_strategy(
    interface: LLMInterface, query: str, encoded_obs: Optional[np.ndarray] = None
):
    return interface.respond_via_text(query, encoded_image=encoded_obs)


def select_action_strategy(
    interface: LLMInterface, info: str, encoded_obs: Optional[np.ndarray] = None
):
    action = interface.respond_from_actions(info, ACTIONS, encoded_image=encoded_obs)
    return action.name.value


# Register strategies in this dict
STRATEGY_DICT = {"default": default_strategy, "select_action": select_action_strategy}


async def image_handler(websocket):
    """
    Handles incoming WebSocket connections, receives image data in chunks,
    and reconstructs the image file once all data has been received.
    """
    # Initialize an empty buffer for the image data and a variable for file extension.
    image_data = b""

    # Listen for incoming messages from the client.
    async for message in websocket:
        data = json.loads(message)

        # The client first sends the file extension metadata.
        # But `PIL.Image.open()` doesn't need it
        if "file_ext" in data:
            print("Received file extension:", data["file_ext"])

        # When a file chunk is received, decode it from Base64 and append to our buffer.
        elif "file_content" in data:
            chunk = base64.b64decode(data["file_content"])
            image_data += chunk
            print("Received a chunk of size:", len(chunk))

        # When the client signals the end of the file, write the accumulated data to disk.
        elif "file_chunk_end" in data:
            print("File upload completed. Reconstructing the image...")
            image = Image.open(io.BytesIO(image_data))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")
            latest_obs = encoded_image

            image_data = b""

            return latest_obs


async def query_handler(websocket, strategy_name, interface, encoded_obs):
    """
    Handles query requests.
    """
    print("Client connected to /query")
    global STRATEGY_DICT
    if (strategy_name is None) or strategy_name not in STRATEGY_DICT:
        strategy = default_strategy
    else:
        strategy = STRATEGY_DICT[strategy_name]
    # async for message in websocket:
    message = await websocket.recv()
    response = strategy(interface, message, encoded_obs)
    await websocket.send(response)


async def handler(websocket, path: str, interface: LLMInterface):
    """
    Unified WebSocket handler that routes to specific handlers based on path.
    """
    global LATEST_OBS
    try:
        if path == "/CAMupload":
            result = await image_handler(websocket)
            if result is not None:
                LATEST_OBS = result
        elif path.startswith("/Query"):
            if path == "Query":
                strategy_name = None
            else:
                strategy_name = path.split("/")[-1]
            await query_handler(websocket, strategy_name, interface, LATEST_OBS)
        else:
            print(f"WARNING: Unknown path {path}")
            await websocket.send(json.dumps({"error": "Invalid path"}))
            await websocket.close()
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"Connection closed: {e}")
    except Exception as e:  # pylint: disable=broad-except
        print(f"Unexpected error: {e}")
        await websocket.send(json.dumps({"error": "Unexpected error occurred"}))
        await websocket.close()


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

    model = LLM.from_config(load_config(f"{DataPath.llm}/default_model_cfg.yaml"))
    # Enable verbose mode to see the underlying prompt and response
    # Enable auto-cot will auto-add a "thought" field for structured query such as candidate filtering
    interface = LLMInterface(model, auto_cot=True, verbose=True)

    # Start the WebSocket server on localhost at default port as 6666.
    server = await websockets.serve(
        lambda ws, path: handler(ws, path, interface), "0.0.0.0", 6666
    )
    print(f"WebSocket server started on ws://{get_local_ip()}:6666")

    await server.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
