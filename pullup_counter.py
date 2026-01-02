#Some necessary imports
#CV2 is used for reading basic mp4 video files and getting frames
#numpy for array manipulations and handles operations working with YOLO model
#YOLO from ultralytics uses the YOLOv8 pose estimation model to detect keypoints on human body like hands, head and shoulders
import cv2
import numpy as np
from ultralytics import YOLO

#I got a video from Youtube that I downloaded. This is the file path for that
VIDEO_PATH = "videos/pullUpVideo.mp4"

#This loads in the YOLOv8 pose model
#It basically gives you the specific coodinares of a person in the frame
model = YOLO("yolov8n-pose.pt")

#This opens up the video file and starts reading it frame by frame, we will use these frames later
cap = cv2.VideoCapture(VIDEO_PATH)


#counts number of pull ups
count = 0

#This checks where the person is relative to the bar
#below the bar: down
#above the bar: up
state = "down"

#size of the boxes drawn aroudn the head and hands for visualization purposes
BOX_SIZE = 20

#Again, for visualization purposes, thickness of the bar line
BAR_THICKNESS = 3

#Loops through the video frame by frame
while cap.isOpened():

    #if ret is true that means the frame was read correctly, frame is the image data of the curre
    ret, frame = cap.read()

    #if frame was not read correctly, break out of the loop. This shows that the video ended or has some error
    if not ret:
        break

    #This passes the frame into the YOLOv8 model and gets the keypoints of the body in the frame
    results = model(frame, verbose=False)

    #This checks if there where any keypoints in the frame
    #We assume there is one person so results[0] is the first person detected
    if results and results[0].keypoints is not None:

        #Get the x,y coordinates of the keypoints
        kpts = results[0].keypoints.xy

        #This checks if at least one person was detected
        if len(kpts) > 0:

            #I converted the keypoints from a tensor to a numpy array
            #This is mainly for visulaization purposes, makes it easier fir OpenCV to mark points and boxes
            kp = kpts[0].cpu().numpy()

            #Gets the keypoints/coodinates for the nose and wrists
            #The array positions are based on the YOLOv8 pose model keypoint indexing
            nose = kp[0]
            left_wrist = kp[9]
            right_wrist = kp[10]

            #Draws the boxes for the head and hands, all for visualization purposes
            for point, label, color in [
                (nose, "Head", (255, 0, 0)),
                (left_wrist, "Left Hand", (0, 255, 0)),
                (right_wrist, "Right Hand", (0, 255, 0))
            ]:
                x, y = int(point[0]), int(point[1])
                cv2.rectangle(frame, (x - BOX_SIZE, y - BOX_SIZE),
                              (x + BOX_SIZE, y + BOX_SIZE), color, 2)
                cv2.putText(frame, label, (x - BOX_SIZE, y - BOX_SIZE - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            #Estimates the average y position of both hands 
            #This is used to estimate where the bar is and draw a box around it
            bar_y = int((left_wrist[1] + right_wrist[1]) / 2)
            bar_top = bar_y - 5
            bar_bottom = bar_y + 5
            cv2.rectangle(frame, (0, bar_top),
                          (frame.shape[1], bar_bottom), (0, 255, 255), BAR_THICKNESS)
            cv2.putText(frame, "Bar", (10, bar_top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            #This calculates the highest point of the head y coodinate as well as the head size
            head_top = nose[1] - BOX_SIZE
            head_height = BOX_SIZE * 2

            #This is the main logic for counting pull-ups based on head position
            #If the head is 75% above the bar, we consider the person to be "up"
            #If the head goes below the bar, we consider the person to be "down"\
            #When the state transitions from "up" to "down", we increment the pull-up count
            if state == "down" and (bar_y - head_top) / head_height >= 0.75:
                state = "up"
            elif state == "up" and nose[1] > bar_y:
                count += 1
                state = "down"
    
    #Shows the counter for the pull ups for visualization purposes
    cv2.putText(frame, f"Pull-ups: {count}", (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

    cv2.imshow("Pull-Up Counter (Head-based)", frame)


    #If the user presses "q", break out of the loop and end the program
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
