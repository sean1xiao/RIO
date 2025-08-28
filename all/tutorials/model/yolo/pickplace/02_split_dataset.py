import pr2
from pr2.models import DataCollector

"""
This tutorial demonstrates how to partition the data collected in the previous
tutorial into training, validation, and testing subsets. The split datasets
will be automatically saved in the /TongVerse/output/models/ directory.

Steps Overview:
    1. **Initialize DataCollector**: In contrast to the previous tutorial
    where you provided a data configuration file when initializing the `DataCollector()`,
    **do not** include a configuration file when initializing the `DataCollector()`
    for dataset splitting.

    2. **Splitting Data**: Use the `split_dataset()` method to divide the data
    into three subsets
        - Training set (in this example: 70%)
        - Validation set (in this example: 20%)
        - Testing set (in this example: 10%)

        Provide the data configuration file (my_data.yaml) generated in
        the previous tutorial as input to the `split_dataset()` method.

Note:
    - Ensure the data configuration file (my_data.yaml) exists in the
        specified directory before running this script.
    - Modify the split ratios or random seed as needed.
"""

SPLIT_RATIO = (0.7, 0.2, 0.1)


def main():
    yolo_dc = DataCollector()
    yolo_dc.split_dataset(
        split_ratio=SPLIT_RATIO, data_config="my_data.yaml", random_seed=41
    )


if __name__ == "__main__":
    main()
    pr2.app.close()
