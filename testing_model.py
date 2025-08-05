#To run this file :- In root folder , enter => python testing_model.py

import cv2                                               #computer vision library used for image and video processing
from cvzone.HandTrackingModule import HandDetector       #cvzone => library for hand tracking, face detection, gesture control, etc   ,   HandTrackingModule => submodule  ,   HandDetector => class for detecting and tracking hand movements
import numpy as np
import math
from keras.models import load_model


# Load trained model
model = load_model("model/HandGestureDetection_Model.keras")

# Labels (in same order as used during training , ie same as folder order )
labels = ['Stop', 'Love', 'Hello', 'Peace', 'Thumbs Down', 'Thumbs Up']

# Constants
offset = 20
imgSize = 350

#webcam and hand detector
cap = cv2.VideoCapture(0)                        #turns on your computer's webcam(internally).    #VideoCapture(0) => to acces pc default webcam  
detector = HandDetector(maxHands=2)
# cap = cv2.VideoCapture(1, cv2.CAP_MSMF)          #(1, cv2.CAP_MSMF) =>  1 :- to access other camera rather than pc default webcam ,     cv2.CAP_MSMF :- it tells OpenCv to use "Microsoft's media foundation API" to open virtual webcam (eg Droid cam (we are using) )



# webcam window resolution (example: 1280x720)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


show_landmark = True            #to switch between landmark and no landmark on hand in webcam
show_prediction = False          #to switch between prediction and no prediction on hand in webcam


while True:
    success, img = cap.read()   
    # img = cv2.flip(img, 1)      #(optional) Flip the image horizontally (mirror effect).   
    if not success:             
        break                  
                                

    hands, img = detector.findHands(img , draw=show_landmark)     # Detect hands and draw landmarks(ie 21 dots on hand)    #show_landmark variable is defined above
    if hands:                                
        hand=hands[0]                        # Gets the first detected hand from the list.
        x,y,w,h=hand['bbox']                 # Extracts the values of bounding box(ie rectangle box in webcam)  =>  x, y: top-left corner of the rectangle box (ie hand)   ,  w, h: width and height of the rectangle box(ie hand)    #imp :- x increases towards right direction , y increases towards down direction      #imagine a box :- x,y => top-left corner , x+w,y+h => bottom-right corner   
        

        imgWhite = np.ones((imgSize,imgSize,3), np.uint8)*255                        #blank white image          
        imgCrop = img[y - offset:y + h+offset  ,   x - offset:x + w + offset ]       #cropped original image       
       
        imgCropShape = imgCrop.shape                       
        
        aspectRatio = h/w
        
        #if heigth > width  (of hand image)
        if aspectRatio > 1:    
            k = imgSize/h                
            wCal = math.ceil(k*w)       
            imgResize = cv2.resize(imgCrop, (wCal,imgSize))       
            imgResizeShape = imgResize.shape
            wGap = math.ceil((imgSize-wCal)/2)                  
            imgWhite[  :  , wGap:wCal+wGap] = imgResize            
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
        
        
        #--------Prcoess for Prediction--------------

        # Resize and prepare image for prediction
        img_input = cv2.resize(imgWhite, (170, 170))           # model is trained on image size 170 , therefore input size for prediction must be same
        img_input = img_input.astype(np.float32) / 255.0       # this converts values ranging from [0 to 255] to [0 to 1] for better working of neural network
        img_input = np.expand_dims(img_input, axis=0)          # model expects a batch of images, not a single one. therefore this wraps image in extra dimension ie convert shape from (170,170,3) to (1, 170, 170, 3), making it look like 1 batch with 1 image.

        # Predict gesture
        prediction = model.predict(img_input)              #send input to model and gets back predicted output,   Output is a list/array of probabilities for each class/gestures (e.g., [0.01, 0.96, 0.02, 0.00, 0.00, 0.01]).
        predicted_index = np.argmax(prediction)            #finds the index of the highest value (probability) from the prediction
        predicted_label = labels[predicted_index]          #this return the actual gesture/class,   from  labels = ['Stop', 'Love', 'Hello',...]
        confidence = round(np.max(prediction) * 100, 2)    #This gives the confidence percentage of the prediction.(ie model is X% sure this image is of class Y)

        # ----------Show prediction on the frame-------------
        
        if show_prediction:
            #filled rectangle above the detected hand for background
            cv2.rectangle(img, (x - offset-10, y - offset - 60), (x - offset + 180, y - offset - 10), (128, 0, 128), cv2.FILLED)           

            #main predicted label (bold and large)
            cv2.putText(img, predicted_label, (x - offset + 5, y - offset - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            #confidence with pacing from the label
            cv2.putText(img, f'({confidence}%)', (x - offset + 5 + len(predicted_label)*17, y - offset - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        #rectangle around the detected hand
        cv2.rectangle(img, (x - offset, y - offset), (x + w + offset, y + h + offset), (128, 0, 128), 3)              #cv2.rectangle(image, pt1, pt2, color, thickness) :- pt1 :- top left corner of image , pt2 :- bottom right corner of image



        # cv2.imshow("ImageCrop", imgCrop)                      #Displays only the cropped image
        # cv2.imshow("ImageWhite", imgWhite)                    #Displays the image on white background

        
    cv2.imshow("Image", img)    # Shows the frame in a popup window named "Image".   #This window keeps updating with live webcam feed.
    


    key = cv2.waitKey(1)              

    # press 'm' to toggle b/w landmark and no landmark
    if key == ord('l'):
        show_landmark = not show_landmark
    # press 'p' to toggle b/w prediction and no prediction
    if key == ord('p'):
       show_prediction = not show_prediction    
    #Press 'x' to exit webcam                                               
    if key == ord('x'):                
        break                         
    

 
cap.release()              #This turns off the webcam.
cv2.destroyAllWindows()    #closes all OpenCV windows (like the one showing the webcam feed).