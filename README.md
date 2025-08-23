**Synthetic Object Detection from CARLA: Dataset Generation & YOLO Benchmark**

The main process of my work is: CARLA → Data generation → YOLOv10 detection →Carla Data improvement

**Executive Summary**

The primary goal of this project is to generate synthetic datasets from the CARLA autonomous driving simulator for training visual neural networks capable of predicting vehicle trajectories. By leveraging CARLA’s ability to simulate realistic urban environments with diverse weather, lighting, and traffic conditions, we created large-scale annotated image datasets, and the vehicles positions, with json files. These datasets are intended to support trajectory prediction models by providing accurate object detection information for surrounding vehicles and other relevant road elements.

To check the quality and reliability of the generated dataset, we employed YOLOv10 as a detection benchmark. YOLOv10 was applied to each captured frame to detect vehicles and compare the results against CARLA’s ground truth annotations, and get a result to compare with Carla json files. This process allowed us to evaluate whether the synthetic data contained sufficient and precise bounding box annotations for downstream training tasks. Furthermore, discrepancies between YOLOv10’s predictions and CARLA’s labels were analyzed to identify potential weaknesses in the dataset generation pipeline, such as annotation misalignment, missed detections, or objects of low relevance being included.

Through this iterative benchmarking and refinement approach, the CARLA dataset was improved for high-quality use in autonomous driving vision models, ensuring that the synthetic training data meets the standards necessary for vehicle moving prediction.

**Background**

CARLA is an open-source urban driving simulator widely used in computer vision research for autonomous driving. It enables the generation of high-quality synthetic traffic scenes with precise ground truth annotations, covering diverse weather, lighting, and traffic conditions. This makes CARLA an attractive tool for training and evaluating vision-based perception systems without the high cost, time, and safety concerns of collecting real-world data.

Synthetic datasets offer several advantages over real-world data: they can be generated at scale, cover rare or hazardous scenarios, and include perfect labels for bounding boxes, segmentation, and other perception tasks. In my option, the biggest advantage is saving money and time, can generate lot data during a short period time. Such capabilities make them especially valuable for developing robust neural networks for autonomous driving.

Object detection is a core task in computer vision, aiming to identify and localize objects within images. The YOLO (“You Only Look Once”) family of single-stage detectors is known for its real-time performance and strong accuracy, making it a common baseline for autonomous driving research. YOLOv10, the latest iteration, achieves an optimal balance between speed and accuracy, making it well-suited for large-scale dataset evaluation.

**Using the public file**

All experiments and analyses in this study were conducted using **Python 3.8.10** in VSCode as the primary programming language environment.

To successfully run my code, the files must be placed inside the **CARLA 0.9.15** directory.  
For installation of **CARLA 0.9.15**, please refer to the following links:

1. <https://carla.readthedocs.io/en/0.9.15/start_quickstart/>
2. <https://github.com/carla-simulator/carla/releases/tag/0.9.15/>

The dataset generation and evaluation workflow is implemented in Python (version 3.8.10). All necessary dependencies, including the CARLA 9.15 should be installed prior to running the scripts.

**Dataset Design**

The experiments were conducted on a workstation equipped with an NVIDIA GeForce RTX 4060 GPU (8GB VRAM, Driver version 555.97, CUDA 12.5), an Intel Core i7-12700H CPU running at 2.4 GHz with 12 cores, and 16 GB DDR4 RAM. Storage was provided by a 1TB NVMe SSD. The operating system used was Microsoft Windows 11 Pro (build 10.0.26100).

Several related synthetic datasets, such as SYNTHI and Virtual KITTI have demonstrated the effectiveness of simulation-generated imagery in advancing perception research. They can fill in the missing scenarios in the real data, such as rare accidents, extreme weather conditions, and special traffic situations. This work builds upon these foundations by leveraging CARLA to generate training and evaluation data, and using YOLOv10 to benchmark detection accuracy.

a. Maps & Routes

The dataset is generated in CARLA Town10, which features a mix of urban and suburban environments. All routes are randomly generated using CARLA’s route planning API, ensuring coverage of various intersections and road layouts. The simulation is run under daytime conditions with clear weather to maximize visibility for object detection tasks.

b. Actors

The traffic environment consists of 100 vehicles of varying types (sedans, SUVs, trucks) spawned at random locations across the town. No pedestrians are generated in this setup. The CARLA Traffic Manager is used with its default traffic rules, including compliance with traffic lights and lane keeping. The ego vehicle and all surrounding vehicles operate using CARLA’s default autopilot behavior.

c. Sensors (camera rig)

An RGB camera (sensor.camera.rgb) and a semantic segmentation camera (sensor.camera.semantic_segmentation) were mounted 2 meters above the ego vehicle to capture frontal views. Both cameras were configured with a r esolution of 640×480 pixels and a horizontal field of view (FOV) of 110°. The simulation ran in synchronous mode at 20 FPS, ensuring deterministic frame capture. The semantic segmentation camera was used primarily for occlusion handling during dataset annotation, while the RGB camera provided the primary input for object detection.

**Implementation Details (How You Generated It)**

To generate high-quality training data for visual neural network models (e.g., YOLOv10), we developed a customized data generation pipeline based on the CARLA 0.9.15 simulator. The default CARLA 3D-to-2D bounding box projection was found to include occluded vehicles and static parked vehicles, and it cannot detect the vehicles just part in the screen, which would introduce noise to the dataset. Our improvements address these issues through semantic segmentation filtering, bounding box post-processing, and dataset cleaning, as detailed below.

**Semantic Segmentation for Occlusion Filtering**

To eliminate false detections of vehicles occluded by buildings, we leveraged CARLA’s semantic segmentation camera to produce pixel-level class maps where each object category is represented by a unique color. Since CARLA version 0.9.15 changed the color palette causing misclassification, we used the stable color mapping from version 0.9.14 to ensure correct vehicle pixel identification.

For each 2D bounding box projected from 3D coordinates, we verified its pixel content on the segmentation map. Bounding boxes largely covered by building colors and lacking sufficient vehicle pixels were filtered out. This occlusion-aware filtering significantly improved the accuracy of vehicle annotations by excluding hidden objects.

