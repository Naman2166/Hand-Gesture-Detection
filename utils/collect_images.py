#To run this file :- navigate to this folder(ie utils) and enter => python collect_images.py

import cv2         #computer vision library used for image and video processing
from cvzone.HandTrackingModule import HandDetector       #cvzone => library for hand tracking, face detection, gesture control, etc   ,   HandTrackingModule => submodule  ,   HandDetector => class for detecting and tracking hand movements
import numpy as np
import math
import time


cap = cv2.VideoCapture(0)    #This turns on your computer's webcam(internally).  #This creates a VideoCapture object (ir camera object) named 'cap'. The argument (0) refers to the default webcam(ie build in camera), if we have multiple camera , we can access it by passing 1,2,3.. in argument (ie in place of 0)
                             #cv2 => library(contains multiple functions/tools) , cap => camera object (it knows how to take pictures) 
detector = HandDetector(maxHands=1)



#attributes used for cropping image below
offset = 20      # use for giving extra space/padding around hand (ie b/w hand and rectangle box shown in webcam)
imgSize = 350


#Folder for storing images (change according the image storing)
folder = "../dataset/open_palm"

counter = 0                  #for counting the number of images saved 


while True:
    success, img = cap.read()   # cap.read() => takes a picture (frame) from the webcam continously in a loop (bcoz of 'while True:' condition) , it returns 2 values (1 boolean value , 1 actual image captured)
    #img = cv2.flip(img, 1)      #(optional) Flip the image horizontally (mirror effect).   #now image will not show in opposite direction
    if not success:             # success => A boolean that tells if the picture was taken properly or not (True/False).
        break                   # img => the actual picture (image frame) captured  
                                # if not success: => If the webcam fails to capture picture, then stop the loop 

    hands, img = detector.findHands(img , draw=False)     # Detect hands and draw landmarks(ie 21 dots on hand)   ,   hands => a list/array of detected hands  ,  img: the same image, but with dots and lines drawn on the hand
    if hands:                                # Checks if at least 1 hand is detected.(ie hands list/array should not be empty)
        hand=hands[0]                        # Gets the first detected hand from the list.
        x,y,w,h=hand['bbox']                 # Extracts the values of bounding box(ie rectangle box in webcam)  =>  x, y: top-left corner of the rectangle box (ie hand)   ,  w, h: width and height of the rectangle box(ie hand)    #imp :- x increases towards right direction , y increases towards down direction      #imagine a box :- x,y => top-left corner , x+w,y+h => bottom-right corner   
        
        # 'x' value => how far the left edge of the hand (rectangle) is from the left of the webcam frame/screen (ie if x=0 means hand touches very left side of webcam frame)
        # 'y' value => how far the top edge of the hand (rectangle)  is from the top of the webcam frame  (ie if y=0 means hand touches top of webcam frame)

        imgWhite = np.ones((imgSize,imgSize,3), np.uint8)*255                  #creating a blank white square image of size "imgSize × imgSize" pixels , (in that all pixels value are 255 , means pure white )  ,  3 => RCB(colored image) (for further puttig a cropped hand inside it)        
        imgCrop = img[y - offset:y + h+offset  ,   x - offset:x + w + offset ]         #Crops the hand (ie rectangle) by adding padding on all sides...now rectangle will be slight bigger
        # imgCrop = img[max(0, y - offset): min(y + h + offset, img.shape[0]),       
        #               max(0, x - offset): min(x + w + offset, img.shape[1])]        # img.shape => returns list/array => [width,heigth]

        imgCropShape = imgCrop.shape                       #returns size of the hand(imgCrop) ie [height,width] ,    eg 180×160 (ie height×width)
        
        aspectRatio = h/w
        
        #if heigth > width  (of hand image)
        if aspectRatio > 1:    
            k = imgSize/h                 #imgSize => size of white square background Image (height,width => 350)  ,   h => heigth of actual image captured (which is displaying inside the white background image)  ,  k => how much to scale the image down so that its height fits inside the square.
            wCal = math.ceil(k*w)        # wCal => width Calculated , w => width of actual image captured
            imgResize = cv2.resize(imgCrop, (wCal,imgSize))      # resize(imgCrop(which need to resize) , (new width, full height) ) 
            imgResizeShape = imgResize.shape
            wGap = math.ceil((imgSize-wCal)/2)                  #gap to leave on both sides for centering
            imgWhite[  :  , wGap:wCal+wGap] = imgResize             #placing resized image(ie imgResize) at center inside White blank image (ie imgWhite).... here heigth fully used thats why 1st column is left blank
                     #height , #width 
        
        # when width > heigth
        else:
            k = imgSize/w                 
            hCal = math.ceil(k*h)        
            imgResize = cv2.resize(imgCrop, (imgSize,hCal))      
            imgResizeShape = imgResize.shape
            hGap = math.ceil((imgSize-hCal)/2)                  
            imgWhite[hGap:hCal+hGap, : ] = imgResize             
                     #height , #width 

        cv2.imshow("ImageCrop", imgCrop)                                            #Displays only the cropped image
        cv2.imshow("ImageWhite", imgWhite)                                           #Displays the image on white background

        
    cv2.imshow("Image", img)    # Shows the frame in a popup window named "Image".   #This window keeps updating with live webcam feed.
    
    #Press 'x' to exit webcam and 's' to save images                                               
    key = cv2.waitKey(1)               # it Wait for 1 milli-second to check if any key is pressed (but do nothing) , unless any conditon is applied with it , ie if any keyboard key is pressed then that condition will execute
    if key == ord('x'):                # therefore here we use 'if' condition here (ie if user press 'x' key , it detects it and exit the loop , ie stop taking picture)
        break                          # ord('x') => returns ASCII value of 'x' character
    elif key == ord('s'):
        counter += 1
        cv2.imwrite(f'{folder}/Image_{time.time()}.jpg', imgWhite)      #saves current imgWhite(ie white-background hand image) ito folder directory  , File will be saved like -> Image_1725312345.123456.jpg
        print(counter)


# All these above functions are running continuously in loop
#Inshort :- VideoCapture(0) => turn on webcam(internally) , read() => takes picture(internally) , imshow() => displays that photo in a popup window .....All this runs continuously in loop, therefore giving us video 
#To exit webcam :- press 'x' (or) in terminal -> press 'ctrl + c'
#To start saving images :- continously press 's' ( 1 press captures 1 image)  
 
cap.release()              #This turns off the webcam.
cv2.destroyAllWindows()    #closes all OpenCV windows (like the one showing the webcam feed).