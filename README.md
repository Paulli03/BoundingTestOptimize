## **Synthetic Object Detection from CARLA: Dataset Generation & YOLO Benchmark**

The main process of my work is: CARLA → Data generation → YOLOv10 detection →Carla Data improvement

### **Executive Summary**

The primary goal of this project is to generate synthetic datasets from the CARLA autonomous driving simulator for training visual neural networks capable of predicting vehicle trajectories. By leveraging CARLA’s ability to simulate realistic urban environments with diverse weather, lighting, and traffic conditions, we created large-scale annotated image datasets, and the vehicles positions, with json files. These datasets are intended to support trajectory prediction models by providing accurate object detection information for surrounding vehicles and other relevant road elements.

To check the quality and reliability of the generated dataset, we employed YOLOv10 as a detection benchmark. YOLOv10 was applied to each captured frame to detect vehicles and compare the results against CARLA’s ground truth annotations, and get a result to compare with Carla json files. This process allowed us to evaluate whether the synthetic data contained sufficient and precise bounding box annotations for downstream training tasks. Furthermore, discrepancies between YOLOv10’s predictions and CARLA’s labels were analyzed to identify potential weaknesses in the dataset generation pipeline, such as annotation misalignment, missed detections, or objects of low relevance being included.

Through this iterative benchmarking and refinement approach, the CARLA dataset was improved for high-quality use in autonomous driving vision models, ensuring that the synthetic training data meets the standards necessary for vehicle moving prediction.

### **Background**

CARLA is an open-source urban driving simulator widely used in computer vision research for autonomous driving. It enables the generation of high-quality synthetic traffic scenes with precise ground truth annotations, covering diverse weather, lighting, and traffic conditions. This makes CARLA an attractive tool for training and evaluating vision-based perception systems without the high cost, time, and safety concerns of collecting real-world data.

Synthetic datasets offer several advantages over real-world data: they can be generated at scale, cover rare or hazardous scenarios, and include perfect labels for bounding boxes, segmentation, and other perception tasks. In my option, the biggest advantage is saving money and time, can generate lot data during a short period time. Such capabilities make them especially valuable for developing robust neural networks for autonomous driving.

Object detection is a core task in computer vision, aiming to identify and localize objects within images. The YOLO (“You Only Look Once”) family of single-stage detectors is known for its real-time performance and strong accuracy, making it a common baseline for autonomous driving research. YOLOv10, the latest iteration, achieves an optimal balance between speed and accuracy, making it well-suited for large-scale dataset evaluation.

### **Using the public file**

All experiments and analyses in this study were conducted using **Python 3.8.10** in VSCode as the primary programming language environment.

To successfully run my code, the files must be placed inside the **CARLA 0.9.15** directory.  
For installation of **CARLA 0.9.15**, please refer to the following links:

1. [https://carla.readthedocs.io/en/0.9.15/start_quickstart/](https://carla.readthedocs.io/en/0.9.15/start_quickstart/"%20\t%20"_new)
2. [https://github.com/carla-simulator/carla/releases/tag/0.9.15/](https://github.com/carla-simulator/carla/releases/tag/0.9.15/"%20\t%20"_new)

The dataset generation and evaluation workflow is implemented in Python (version 3.8.10). All necessary dependencies, including the CARLA 9.15 should be installed prior to running the scripts.

### **Dataset Design**

The experiments were conducted on a workstation equipped with an NVIDIA GeForce RTX 4060 GPU (8GB VRAM, Driver version 555.97, CUDA 12.5), an Intel Core i7-12700H CPU running at 2.4 GHz with 12 cores, and 16 GB DDR4 RAM. Storage was provided by a 1TB NVMe SSD. The operating system used was Microsoft Windows 11 Pro (build 10.0.26100).

Several related synthetic datasets, such as SYNTHI and Virtual KITTI have demonstrated the effectiveness of simulation-generated imagery in advancing perception research. They can fill in the missing scenarios in the real data, such as rare accidents, extreme weather conditions, and special traffic situations. This work builds upon these foundations by leveraging CARLA to generate training and evaluation data, and using YOLOv10 to benchmark detection accuracy.

**a. Maps & Routes**

The dataset is generated in CARLA Town10, which features a mix of urban and suburban environments. All routes are randomly generated using CARLA’s route planning API, ensuring coverage of various intersections and road layouts. The simulation is run under daytime conditions with clear weather to maximize visibility for object detection tasks.

**b. Actors**

The traffic environment consists of 100 vehicles of varying types (sedans, SUVs, trucks) spawned at random locations across the town. No pedestrians are generated in this setup. The CARLA Traffic Manager is used with its default traffic rules, including compliance with traffic lights and lane keeping. The ego vehicle and all surrounding vehicles operate using CARLA’s default autopilot behavior.

**c. Sensors (camera rig)**

An RGB camera (sensor.camera.rgb) and a semantic segmentation camera (sensor.camera.semantic_segmentation) were mounted 2 meters above the ego vehicle to capture frontal views. Both cameras were configured with a r esolution of 640×480 pixels and a horizontal field of view (FOV) of 110°. The simulation ran in synchronous mode at 20 FPS, ensuring deterministic frame capture. The semantic segmentation camera was used primarily for occlusion handling during dataset annotation, while the RGB camera provided the primary input for object detection.

### **Implementation Details (How You Generated It)**

To generate high-quality training data for visual neural network models (e.g., YOLOv10), we developed a customized data generation pipeline based on the CARLA 0.9.15 simulator. The default CARLA 3D-to-2D bounding box projection was found to include occluded vehicles and static parked vehicles, and it cannot detect the vehicles just part in the screen, which would introduce noise to the dataset. Our improvements address these issues through semantic segmentation filtering, bounding box post-processing, and dataset cleaning, as detailed below.

### **Semantic Segmentation for Occlusion Filtering**

To eliminate false detections of vehicles occluded by buildings, we leveraged CARLA’s semantic segmentation camera to produce pixel-level class maps where each object category is represented by a unique color. Since CARLA version 0.9.15 changed the color palette causing misclassification, we used the stable color mapping from version 0.9.14 to ensure correct vehicle pixel identification.

For each 2D bounding box projected from 3D coordinates, we verified its pixel content on the segmentation map. Bounding boxes largely covered by building colors and lacking sufficient vehicle pixels were filtered out. This occlusion-aware filtering significantly improved the accuracy of vehicle annotations by excluding hidden objects.


![sample compare](image/1.png)


### **Bounding Box Merging for Close Vehicles**

To reduce redundant bounding boxes caused by closely positioned vehicles, we implemented a merging strategy based on the intersection area ratio. Specifically, if the intersection between two bounding boxes covers at least 80% of one box’s area, we consider one box nested inside the other and remove the nested box to merge them into a single bounding box.

This approach filters out highly overlapping boxes, improving annotation quality by avoiding duplicate detections of the same or adjacent vehicles.

![Sample_code1](image/2.png)

### **Checking the partial bounding box**

To ensure the quality and completeness of bounding boxes, especially for vehicles partially visible at the image edges, we applied a multi-step validation and filtering process. First, bounding boxes with invalid dimensions—those with zero or negative width or height—were discarded. Then, we retained bounding boxes that were at least partially inside the image frame by checking whether any part of the box overlapped with the image boundaries. Coordinates extending beyond the image limits were clipped to valid ranges to avoid negative values or values exceeding the image dimensions.

Additionally, to prevent overly large bounding boxes caused by vehicles very close to the camera—which can degrade the quality and stability of the training data—we filtered out any bounding boxes covering more than 40% of the total image area. This approach balances retaining useful partially visible vehicle data while removing invalid or noisy bounding boxes, thereby improving dataset accuracy and robustness
![sample_code2](image/3.png)

### **JSON Annotation and Frame Generation**

After bounding box validation, we prepare and store both visual and annotation data for each frame. First, the existing JSON annotation and frame output directories are cleaned using safe_rmtree(), which safely removes old files and recreates empty folders to ensure no residual data interferes with new results. This process is applied to the JSON annotation folder, image output folder, and segmentation output folder.

For each validated bounding box, the annotation is appended to final_annotations for later analysis, drawn on the image using cv2.rectangle(), and stored in frame_json\["annotations"\] for serialization. The JSON file name is generated based on the frame index (e.g., frame_0001.json), and the annotation dictionary is written to disk with proper indentation.

Correspondingly, the processed image frame is saved in the output directory as a .png file (e.g., frame_0001.png), and the segmentation visualization is stored in the segmentation directory (e.g., seg_0001.png). The frame counter is incremented after each iteration to ensure consistent file indexing across all outputs.

### **Removing Static Parked Vehicles in CARLA for Dataset Consistency**

To ensure consistency between the CARLA simulation’s perception and the training dataset, we disabled static parked vehicles that are part of the city map layer but not recognized by the ego vehicle’s sensors. This was achieved by calling:

### **world.unload_map_layer(carla.MapLayer.ParkedVehicles)**

This function removes all non-dynamic parked vehicle objects from the scene, preventing them from appearing in the generated bounding boxes and JSON annotations. As a result, only dynamically spawned vehicles remain, aligning the dataset with actual perception logic.

For additional testing or varying the detection environment, the simulation world can be reloaded with a different map using:

### **client.load_world(new_map_name)**

This allows evaluation of bounding box accuracy across different urban layouts and traffic conditions.

### **YOLO Experiment Setup**  
We employed the YOLOv10-m model, initialized with weights pretrained on the COCO dataset. The input resolution was set to 736×736 pixels, with a confidence threshold of 0.25 for object detection. Model inference was conducted using the result other trained.

Model performance was evaluated following the COCO evaluation protocol using two key metrics: **mAP@0.5**, which calculates the mean average precision based on a fixed Intersection over Union (IoU) threshold of 0.5, indicating the proportion (the proportion for all the flames precision adding together to get the final average precision)of predicted bounding boxes with at least 50% overlap with ground truth considered correct; and **mAP@\[0.5:0.95\]**, which averages the precision over multiple IoU thresholds from 0.5 to 0.95 in increments of 0.05, in normal condition larger than 0.7, providing a more comprehensive and stringent evaluation of the model’s detection accuracy and robustness.

The evaluation results show that the bounding boxes generated in CARLA achieved a detection performance with mAP values above 0.70 when tested against YOLO-based recognition. This indicates a high level of agreement between the simulated bounding boxes and YOLO’s predictions, demonstrating that the CARLA-generated annotations are of sufficient quality to be used as reliable training data for object detection models.

### **limitation**：

A key limitation occurs when a car is partially visible and very close to the camera — it may cover a large area of the screen. In such cases, the bounding box can exceed 40% of the image, and will therefore be skipped. Meanwhile, a smaller car hidden behind this large one may get detected, which leads to inaccurate training data.


![limit](image/4.png)

