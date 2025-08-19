import shutil
import carla
import random
import queue
import numpy as np
import cv2
import time
import subprocess
import psutil
import os
import json

#design the color needed for the segmentation, the color we detected by boundingbox is 14 mainly
#using the segmentation, we can avoid to detect the cars blocked by the buidling
CUSTOM_CARLA_COLORS = {
    0:  (0, 0, 0),           # Unlabeled
    1:  (128, 64, 128),      # Roads
    2:  (232, 35, 244),      # Sidewalks
    3:  (70, 70, 70),        # Building
    4:  (156, 102, 102),     # Wall
    5:  (153, 153, 190),     # Fence
    6:  (153, 153, 153),     # Pole
    7:  (30, 170, 250),      # TrafficLight
    8:  (0, 220, 220),       # TrafficSign
    9:  (35, 142, 107),      # Vegetation
    10: (152, 251, 152),     # Terrain
    11: (180, 130, 70),      # Sky
    12: (60, 20, 220),       # Pedestrian
    13: (60, 20, 220),         # Rider
    14: (142, 0, 0),         # Car
    15: (70, 0, 0),          # Truck
    16: (100, 60, 0),        # Bus
    17: (100, 80, 0),        # Train
    18: (60, 20, 220),         # Motorcycle
    19: (60, 20, 220),       # Bicycle
    20: (160, 190, 110),     # Static
    21: (50, 120, 170),      # Dynamic
    22: (80, 90, 55),        # Other
    23: (150, 60, 45),       # Water
    24: (50, 234, 157),      # RoadLine
    25: (81, 0, 81),         # Ground
    26: (100, 100, 150),     # Bridge
    27: (140, 150, 230),     # RailTrack
    28: (180, 165, 180),     # GuardRail
}


# this is different path way depended on different storage position, to start the Carla, the code can start the carla when needed
carla_path = r"C:\\CARLA_0.9.15\WindowsNoEditor\CarlaUE4.exe"
carla_process = subprocess.Popen(carla_path, shell=True)
json_folder = "json_files"

output_dir = "output_frames"
segmentation_dir = os.path.join(output_dir, "segmentation")
os.makedirs(segmentation_dir, exist_ok=True)

"""
    Delete directory safely, with retry on PermissionError.
    If still not removable, rename and attempt again.
    
    Safe deletion of directory: If there is a permission error, retry; if it still fails, try renaming and then deleting.
"""
def safe_rmtree(path, retries=5):
    for i in range(retries):
        try:
            if os.path.exists(path):
                shutil.rmtree(path)
            break
        except PermissionError:
            print(f"delete {path} fail，retry to test ({i+1}/{retries}) ...")
            time.sleep(3)
    if os.path.exists(path):  
        print(f"⚠️ can not delete {path}，try to rename and delete ")
        os.rename(path, path + "_old")
        shutil.rmtree(path + "_old", ignore_errors=True)

# Clean up previous outputs (JSON files, images) to avoid conflicts
safe_rmtree(json_folder)
os.makedirs(json_folder)

safe_rmtree(output_dir)
os.makedirs(output_dir)
os.makedirs(segmentation_dir, exist_ok=True)

# connect with the  Carla needed, wait 20s to start
print("Waiting for Carla to start...")
time.sleep(20)
# Connect to the CARLA server
client = carla.Client('localhost', 2000)
client.set_timeout(20.0)
world = client.get_world()
#the behind two lines codes are very useful, they can help change the map for carla
#new_map_name = 'Town03'
#client.load_world(new_map_name)

# Disable parked vehicles to improve bounding box accuracy
# (removes static vehicle objects that may interfere with detection)
world.unload_map_layer(carla.MapLayer.ParkedVehicles)
bp_lib = world.get_blueprint_library()

# Select a random spawn point and try to spawn the target vehicle
spawn_points = world.get_map().get_spawn_points()
vehicle_bp = bp_lib.find('vehicle.lincoln.mkz_2020')
vehicle = world.try_spawn_actor(vehicle_bp, random.choice(spawn_points))

if vehicle is None:
    print("the car does not generate successfully")
    exit()

# Spawn 100 non-player character (NPC) vehicles at random spawn points across the map.
# Each vehicle is randomly selected from available blueprints and set to autopilot mode.
for i in range(100):
    vehicle_bp = random.choice(bp_lib.filter('vehicle'))
    npc = world.try_spawn_actor(vehicle_bp, random.choice(spawn_points))
    if npc:
        npc.set_autopilot(True)

# Create and attach an RGB camera sensor to the ego vehicle.
# This camera captures regular RGB images for perception or visualization.
camera_bp = bp_lib.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '640')
camera_bp.set_attribute('image_size_y', '480')
camera_bp.set_attribute('fov', '110')
# Define camera position relative to the vehicle (e.g., 2 meters above the ego vehicle)
camera_init_trans = carla.Transform(carla.Location(z=2))
# Spawn the camera and attach it to the ego vehicle
camera = world.spawn_actor(camera_bp, camera_init_trans, attach_to=vehicle)

# Check if the RGB camera was spawned successfully
if camera is None:
    print("camera do not generate successfully")
    vehicle.destroy()
    exit()

# Create a semantic segmentation camera (used for data extraction only, no listener attached)
# this is sepcial used to stop detecting the cars behind the buildings
sem_bp = bp_lib.find('sensor.camera.semantic_segmentation')
sem_bp.set_attribute('image_size_x', '640')
sem_bp.set_attribute('image_size_y', '480')
sem_bp.set_attribute('fov', '110')
sem_camera = world.spawn_actor(sem_bp, camera_init_trans, attach_to=vehicle)



# Enable autopilot for the ego vehicle to allow automatic navigation
vehicle.set_autopilot(True)

# Enable synchronous mode for deterministic simulation
settings = world.get_settings()
  # Force the simulation to run in sync with the script
  # which means each time world.tick() is called, CARLA will advance one frame.
settings.synchronous_mode = True
  # Set a fixed time-step (20 FPS a second)
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)

# Create queues to store incoming camera data
image_queue = queue.Queue()
sem_queue = queue.Queue()

# Attach a listener only to the RGB camera
# Push new frames into the RGB queue
camera.listen(image_queue.put)


w, h = 640, 480
fov = 110


def build_projection_matrix(w, h, fov):
    """
    Build the camera intrinsic projection matrix K.
    
    Parameters:
        w (int): Image width in pixels.
        h (int): Image height in pixels.
        fov (float): Camera horizontal field of view in degrees.
        
    Returns:
        K (np.ndarray): 3x3 camera intrinsic matrix.
    """
    focal = w / (2.0 * np.tan(fov * np.pi / 360.0))
    K = np.identity(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = w / 2.0
    K[1, 2] = h / 2.0
    return K

# Build intrinsic matrix K using image size and FOV
K = build_projection_matrix(w, h, fov)

def get_image_point(loc, K, w2c):
    """
    Project a 3D world coordinate point into 2D image pixel coordinates.
    
    Parameters:
        loc (carla.Location): 3D point in world coordinates.
        K (np.ndarray): Camera intrinsic matrix.
        w2c (np.ndarray): 4x4 world-to-camera transformation matrix.
        
    Returns:
        np.ndarray: 2D pixel coordinates [x, y].
    """
    point = np.array([loc.x, loc.y, loc.z, 1])
    point_camera = np.dot(w2c, point)
    point_camera = [point_camera[1], -point_camera[2], point_camera[0]]
    point_img = np.dot(K, point_camera)
    point_img[0] /= point_img[2]
    point_img[1] /= point_img[2]
 
    return point_img[0:2]

def box_area(box):
    """
    Calculate the area of a bounding box.
    
    Parameters:
        box (tuple/list): Bounding box in format (x, y, width, height).
        
    Returns:
        float: Area of the bounding box.
    """

    _, _, w, h = box
    return w * h

def intersection_area(boxA, boxB):
    """
    Compute whether the intersection area between boxA and boxB
    is at least 80% of boxA's area.
    
    Parameters:
        boxA (tuple/list): Bounding box A (x, y, width, height).
        boxB (tuple/list): Bounding box B (x, y, width, height).
        
    Returns:
        bool: True if intersection area >= 80% of boxA's area, else False.
    """
    # we use this method to combine the bounding box together
    # if 80% of one decting vehichle in another bounding box, then combine them together
    
    ax1, ay1, aw, ah = boxA
    bx1, by1, bw, bh = boxB
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    # Calculate overlap rectangle   
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_A = aw * ah
    return inter_area / area_A >= 0.8


    
def filter_nested_boxes(boxes):
    """
    Filters out nested bounding boxes from a list.

    Only keeps boxes that are not overlapped (intersected) by any other box in the list.

    Parameters:
        boxes (list of dict): 
            A list where each element is a dictionary containing a "bbox" key,
            and the value is a list or tuple in the form [x, y, width, height].

    Returns:
        list of dict:
            A new list with only the non-nested (non-overlapping) boxes.

    Description:
        For each box A in the list:
            - Check all other boxes B (B ≠ A)
            - If any B overlaps with A (intersection_area is non-zero), mark A as nested
            - If A is not nested with any B, add it to the output list

        Note: 
            The current implementation treats any intersection as nesting.
            It does not check for full containment — just overlap.

    """
    keep = []
    for i, boxA in enumerate(boxes):
        # Flag to indicate whether boxA is nested in another box
        is_nested = False
        for j, boxB in enumerate(boxes):
            if i != j:
                # If boxA intersects with boxB, mark it as nested
                if intersection_area(boxA["bbox"], boxB["bbox"]):
                    is_nested = True
                    break
        if not is_nested:
            keep.append(boxA)
    return keep



def point_in_canvas(pos, img_h, img_w):
    """
    Check if a point is inside the image canvas.

    Parameters:
        pos (tuple): The (x, y) position of the point.
        img_h (int): The height of the image.
        img_w (int): The width of the image.

    Returns:
        bool: True if the point is within the image bounds; False otherwise.
    """
    return 0 <= pos[0] < img_w and 0 <= pos[1] < img_h

def box_partially_in_canvas(x_min, y_min, x_max, y_max, img_w, img_h):
    """
    Check if a bounding box is at least partially within the image canvas.

    Parameters:
        x_min, y_min (float): Top-left coordinates of the box.
        x_max, y_max (float): Bottom-right coordinates of the box.
        img_w (int): Image width.
        img_h (int): Image height.

    Returns:
        bool: True if the box has any overlap with the image; False if it's completely outside.
    """
     #The box is partially in the canvas if it is not completely outside the image bounds
     # the purpose of this method is to bounding the vehicles that partially in the image
    return not (x_max < 0 or x_min >= img_w or y_max < 0 or y_min >= img_h)




def is_bbox_valid_by_segmentation(bbox, segmentation_image, target_colors, threshold):
    """
    Check whether the bounding box is valid based on a semantic segmentation image.
    which means it is to check the bounding vehicles in segmentation conidtion, this is very
    important because it will solve the shelter problems.

    Args:
        bbox (list or tuple): Bounding box coordinates in the format [x1, y1, x2, y2].
        segmentation_image (np.ndarray): The semantic segmentation image (usually RGB).
        target_colors (list of tuples): List of RGB color values representing target classes.
        threshold (float): Minimum required ratio of target-colored pixels in the bbox region.

    Returns:
        bool: True if the box is valid (target-colored pixels ratio ≥ threshold and ≤ 90%), False otherwise.
    """
    x1, y1, x2, y2 = map(int, bbox)
    x1 = np.clip(x1, 0, segmentation_image.shape[1])
    x2 = np.clip(x2, 0, segmentation_image.shape[1])
    y1 = np.clip(y1, 0, segmentation_image.shape[0])
    y2 = np.clip(y2, 0, segmentation_image.shape[0])

  # Crop the corresponding region from the segmentation image
    cropped = segmentation_image[y1:y2, x1:x2]
    if cropped.size == 0:
        print("Cropped region is empty!")
        return False

 

   # Create a binary mask where True indicates pixels that match any target color
    
    total_mask = np.zeros(cropped.shape[:2], dtype=bool)
    for color in target_colors:
        color_array = np.array(color, dtype=np.uint8)
        mask = np.all(cropped == color_array, axis=-1)
        total_mask |= mask  # Combine masks using logical OR

    # Compute the ratio of visible (matched) pixels
    visible_pixels = np.sum(total_mask)
    total_pixels = total_mask.size

    ratio = visible_pixels / total_pixels

    return (ratio >= threshold and ratio <= 0.90)




def apply_custom_palette(image_seg):
    """
    Converts a CARLA semantic segmentation image to a colorized RGB image using a custom palette.

    Parameters:
        image_seg (carla.Image): The input semantic segmentation image from CARLA simulator.
                                 Each pixel encodes a label ID in the blue channel.

    Returns:
        np.ndarray: An RGB image where each label ID is mapped to a specific color
                    defined in CUSTOM_CARLA_COLORS dictionary.
    """
    # Extract label ID (semantic label)
    seg_data = np.frombuffer(image_seg.raw_data, dtype=np.uint8)
    seg_data = np.reshape(seg_data, (image_seg.height, image_seg.width, 4))
    label_img = seg_data[:, :, 2]  # Obtain semantic labels (usually in the B channel)

    # Create an empty colored image
    color_img = np.zeros((image_seg.height, image_seg.width, 3), dtype=np.uint8)

    # Traverse the tag mapping and color it
    for label_id, color in CUSTOM_CARLA_COLORS.items():
        mask = (label_img == label_id)
        color_img[mask] = color

    return color_img


def kill_process_and_children(proc_pid):
    """
    Recursively terminates a process and all of its child processes.

    Parameters:
        proc_pid (int): The process ID (PID) of the parent process to terminate.

    Description:
        This function is useful for safely shutting down background processes 
        that may have spawned multiple subprocesses, such as CARLA or Python 
        simulation scripts. It is very important because it will help the machine 
        to restart a new project.

    Note:
        If the process does not exist (e.g., it has already been terminated), 
        the function will silently ignore the error.
    """
    try:
        parent = psutil.Process(proc_pid)
          # Iterate and kill all child processes
        for child in parent.children(recursive=True):
            child.kill()
              # Finally, kill the parent process itself
        parent.kill()
    except psutil.NoSuchProcess:
        pass



# record the start time
start_time = time.time()
frame_count = 0

# main loop
while time.time() - start_time < 20:
   

    # Temporarily bind the semantic camera to obtain one frame of data
    sem_camera.listen(sem_queue.put)
    world.tick()
    # Obtain semantic segmentation image
    sem_image = sem_queue.get()


    
    # Obtain color semantic map (using custom color palette)
    seg_vis = apply_custom_palette(sem_image)
    
   # Save the color semantic segmentation image
   # Add visual inspection after applying custom palette
    cv2.imshow("Segmentation Preview", seg_vis)
    cv2.waitKey(1)  # show one second

    seg_filename = os.path.join(segmentation_dir, f"seg_{frame_count:04d}.png")
    cv2.imwrite(seg_filename, seg_vis)
    
    # Obtain the original semantic ID map (for bbox filtering)
    sem_raw = np.frombuffer(sem_image.raw_data, dtype=np.uint8)
    sem_raw = np.reshape(sem_raw, (sem_image.height, sem_image.width, 4))
    
    # Remove the semantic camera monitoring
    sem_camera.stop()
    
    # solve the RBG flames
    if not image_queue.empty():
        image = image_queue.get()
        img = np.reshape(np.copy(image.raw_data), (image.height, image.width, 4))[:, :, :3]
        img = img.astype(np.uint8)

        frame_filename = os.path.join(output_dir, f"frame_{frame_count:04d}.png")
        cv2.imwrite(frame_filename, img)

        world_2_camera = np.array(camera.get_transform().get_inverse_matrix())
        # this is used to keep flame json files, save the useful data
        frame_json = {
            "info": {
                "description": "CARLA Simulation Frame Data",
                "frame_id": frame_count,
                "author": "Zhiyi Li",
                "timestamp": "2025/3/13"
            },
            "image": {
                "file_name": frame_filename,
                "height": image.height,
                "width": image.width
            },
            "annotations": []
        }

        all_annotations = []
        #this is the color we need to detected
        target_colors = [
    (70, 0, 0),        # car
    (100, 60, 0),      # bus
    (142, 0, 0),        # truck 
    (100, 80, 0),        # Train
     
   
]
        #this area is relative small, so the lower percentage can help us to detect
        target_colors_ride = [
    (60, 20, 220),     # pedestrian,motorcycle,bicycle
   
]
        
        # Iterate over all vehicle actors in the scene
        for npc in world.get_actors().filter('*vehicle*'):
             # Exclude the ego vehicle from processing
            if npc.id != vehicle.id:
                bb = npc.bounding_box
                # calculate the distance between the ego vehicle
                dist = npc.get_transform().location.distance(vehicle.get_transform().location)

                if dist < 60:

                    forward_vec = vehicle.get_transform().get_forward_vector()
                    # Vector from the self-vehicle to the target vehicle
                    ray = npc.get_transform().location - vehicle.get_transform().location
                    
                       # dot > 0 means the target is in front of the ego vehicle
                    if forward_vec.dot(ray) > 0:
                        # Convert the NPC vehicle’s bounding box to image coordinates
                        verts = [v for v in bb.get_world_vertices(npc.get_transform())]
                        x_min, x_max = float('inf'), float('-inf')
                        y_min, y_max = float('inf'), float('-inf')

                        for vert in verts:
                            # Convert world coordinates to image pixels
                            p = get_image_point(vert, K, world_2_camera)
                            x_min = min(x_min, p[0])
                            x_max = max(x_max, p[0])
                            y_min = min(y_min, p[1])
                            y_max = max(y_max, p[1])

                        # Ensure the bounding box is not completely outside the image
                        if x_min < x_max and y_min < y_max:
                            if x_min < w and x_max > 0 and y_min < h and y_max > 0:
                                # Crop the boundaries to prevent ghost frames
                                x_min = max(0, x_min)
                                y_min = max(0, y_min)
                                x_max = min(w - 1, x_max)
                                y_max = min(h - 1, y_max)
                                # Compute bounding box width and height
                                box_width = x_max - x_min
                                box_height = y_max - y_min
                                box_area = box_width * box_height
                                image_area = w * h

                                # Skip too-large boxes (> 40% of image area)
                                if box_area / image_area < 0.4:
                                    all_annotations.append({
                                        "bbox": [x_min, y_min, box_width, box_height],
                                        #id ask, what kind
                                        "object_id": npc.id,
                                         "object_category": npc.type_id
                                    })

        # Remove nested bounding boxes 
        filtered_annotations = filter_nested_boxes(all_annotations)
        final_annotations = []
        
        for ann in filtered_annotations:
             # Extract bounding box position and size
            x, y, w_box, h_box = ann["bbox"]
            bbox = [x, y, x + w_box, y + h_box]

            # Check if the box overlaps with enough target pixels in the segmentation map
            # keep the precision of the bounding box
            if is_bbox_valid_by_segmentation(bbox, seg_vis, target_colors, 0.35):
                # Keep the annotation
                final_annotations.append(ann)
                # Draw red bounding box on image
                cv2.rectangle(img, (int(x), int(y)), (int(x + w_box), int(y + h_box)), (0, 0, 255), 2)
                # Add to frame-level JSON annotations
                frame_json["annotations"].append(ann)

            # Check again for rideable object types using a different color list and a lower threshold (0.25)
            # the riding vehicles pixels are smaller than normal vehicles
            if is_bbox_valid_by_segmentation(bbox, seg_vis, target_colors_ride, 0.25):
                final_annotations.append(ann)
                cv2.rectangle(img, (int(x), int(y)), (int(x + w_box), int(y + h_box)), (0, 0, 255), 2)
                frame_json["annotations"].append(ann)




            
        # Construct the save path for the JSON file, formatting the filename as "frame_0001.json", "frame_0002.json", etc.
        json_filename = os.path.join(json_folder, f"frame_{frame_count:04d}.json")
        # Save the current frame's annotation data into a JSON file
        with open(json_filename, 'w') as json_file:
            json.dump(frame_json, json_file, indent=4)
        # Increment the frame counter for saving the next frame
        frame_count += 1
        # Display the image frame with drawn bounding boxes for visualization
        cv2.imshow('Camera', img)

        # the project will stop when press the q
        if cv2.waitKey(3) == ord('q'):
            break

# clean the resource, make sure the project can run successfully if we restart it
# Destroy the RGB camera sensor
camera.destroy()
# Destroy the semantic segmentation camera sensor
sem_camera.destroy()
# Destroy the vehicle
vehicle.destroy()
# Restore the original CARLA world settings (e.g., disable sync mode)
world.apply_settings(settings)




print("Closing CARLA...")
kill_process_and_children(carla_process.pid)
# close all the carla windows.
cv2.destroyAllWindows()
print("CARLA closed.") 
