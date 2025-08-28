import chromadb
import cv2
from ultralytics import YOLOWorld

import pr2
from pr2.envs.env import Env
from pr2.llm_client import LLM
from pr2.models.kb.knowledgebase_utils import (
    delete_collection,
    get_or_create_knowledge_collection,
    load_knowledge_from_directory,
    load_knowledge_from_file,
)
from pr2.models.llm.llm_interface import LLMInterface
from pr2.pathcfg import DataPath, load_config
from tutorials.model.llm.appendix_utils import setup_exmaple_env

"""
In this tutorial, we demonstrate how to store data (text information or
image descriptions) in a database and retrieve knowledge to enhance the
performance of an LLM.

Additionally, we showcase how to set the detection object class
and use a visual model(yolo) to identify them.

Through this tutorial, we aim to help students learn how to
utilize these api effectively.
"""


def save_observed_objects_as_knowledge(
    env: Env,
    collection: chromadb.Collection,
    yolo_model: YOLOWorld,
    llm_interface: LLMInterface,
):
    """Save descriptions of detected objects in the robot's current view
    into a knowledge collection.

    Args:
        env (Env): The environment from which the robot obtains its current
            view.
        collection: The knowledge collection to save detected objects into.
        yolo_model (YOLOWorld): The YOLO model used to detect objects in the
            robot's view.
        llm_interface (LLMInterface): The language model interface used to
            query for object descriptions.

    Returns:
        None
    """
    robot = env.get_robot()
    rgb = robot.get_obs("rgb")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    yolo_result = yolo_model.predict(bgr)[0]

    # enumerate detected objects
    ids = []
    documents = []
    for i, box in enumerate(yolo_result.boxes):
        class_name: str = yolo_result.names[i]
        if class_name == "ground":
            continue

        results = collection.get(where={"id": class_name})
        if results["ids"]:  # object has been added to collection
            continue

        # draw a single box
        x_min, y_min, x_max, y_max = map(int, box.xyxy[0])
        image_with_bbox = rgb.copy()
        cv2.rectangle(image_with_bbox, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
        _, encoded_img = LLM.process_image(image_with_bbox, with_base64_png=True)
        # query llm to get description of boxed object
        class_str = class_name.replace("_", " ")
        question = f"""红色框中是一个`{class_str}`, 按以下格式描述它
1. 描述它是什么, 说明它的类别和
2. 描述它的位置, 说明它在地上还是其他物体上, 和什么放在一起
描述不要出现“红色框”, 不要包含没有要求的内容, 具体描述`{class_str}`是什么, 在什么物体旁边. 描述不要出现“红色框”, 不要包含其他内容."""
        description = llm_interface.respond_via_text(question, encoded_img)

        ids.append(class_name)
        documents.append(description)

    collection.add(ids=ids, documents=documents)
    added_num = len(ids)
    results = collection.get()
    total_num = len(results["ids"])
    print(f"Added {added_num} objects, there are {total_num} knowledge in total.")
    print("List all knowledge")
    results = collection.get()
    print("IDs:", results["ids"])
    print("Documents:", results["documents"])


def test_loading_knowledge(collection: chromadb.Collection, interface: LLMInterface):
    """Test function for loading and querying a knowledge base.
    This function performs the following operations:
    1. Loads knowledge from a specified file, string, or a directory.
    2. Tests the LLM's response with and without querying the knowledge base.
    3. Queries the knowledge base with a specified query and prints the top
    results.

    Args:
        collection: The knowledge collection to be tested.
        interface (LLMInterface): The language model interface used for
        querying the LLM.

    Returns:
        None
    """
    file_path = "tutorials/model/llm/example_knowledgebase/aelos.txt"

    print("Load knowledge from file:", file_path)
    load_knowledge_from_file(collection, file_path)
    print("=" * 80)

    print("Add example knowledge")
    collection.add(
        ids=["example_1"],
        documents=["ids 是每条数据的id, documents参数就是需要写入的文本"],
    )

    print("List all knowledge")
    results = collection.get()
    print("IDs:", results["ids"])
    print("Documents:", results["documents"])
    print("Embeddings:", results["embeddings"])
    print("Metadatas:", results["metadatas"])
    print("=" * 80)

    dir_path = "tutorials/model/llm/example_knowledgebase"
    print("Load knowledge from directory:", dir_path)
    load_knowledge_from_directory(collection, dir_path)
    print("=" * 80)

    print("Test LLM w/wo knowledge")
    question = "今天天气怎么样?"
    interface.print_to_console(question, role="user")

    print("Without knowledge: ")
    response = interface.respond_via_text(question)
    interface.print_to_console(response)

    print("With knowledge: ")
    num = 3
    print(f"Query <= {num} knowledges")
    results = collection.query(query_texts=[question], n_results=num)
    context = []
    # Read the 1st result (i.e. results[KEY][0]) for the 1st query in `query_texts`
    for idx, document in enumerate(results["documents"][0]):
        context.append(document)
        print(f"Result {idx + 1}:")
        if "ids" in results:
            print(f"ID: {results['ids'][0][idx]}")
        print(f"Document: {document}")
    context = "\n".join(results["documents"][0])

    question2 = f"""根据参考知识回答问题
问题: {question}
参考知识: {context}"""
    response = interface.respond_via_text(question2)
    interface.print_to_console(response)
    print("=" * 80)


def main():
    # 1. Set up the environment
    env = setup_exmaple_env()

    # 2. Set up the LLM client and agent
    model_config = load_config(f"{DataPath.llm}/default_model_cfg.yaml")
    model = LLM.from_config(model_config)
    llm_interface = LLMInterface(model, verbose=False)

    # 3. Set up Yolo Model
    yolo = YOLOWorld(f"{DataPath.yolo}/pretrained_kitchen_model.pt")
    # Optimized yolo model to detect only the classes defined
    yolo.set_classes(
        ["table", "wine", "coffee_machine", "apple", "milk", "window", "wall", "ground"]
    )

    # KB will be saved at `DataPath.llm/kb/`
    kb1 = get_or_create_knowledge_collection("kb1")
    test_loading_knowledge(kb1, llm_interface)
    delete_collection("kb1")  # Remove this line if you do not want to clean KB

    kb2 = get_or_create_knowledge_collection("obs")
    save_observed_objects_as_knowledge(env, kb2, yolo, llm_interface)
    delete_collection("obs")  # Remove this line if you do not want to clean KB


if __name__ == "__main__":
    main()
    pr2.app.close()
