import cv2

print("🔍 Searching for available camera indexes...")

for i in range(10):
    print(f"🔄 Trying index {i}...")
    cap = cv2.VideoCapture(i, cv2.CAP_MSMF)

    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ Camera index {i} is working! Showing live feed (press 'q' to close).")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Lost connection to camera.")
                    break
                cv2.imshow(f"Camera Index {i}", frame)

                # Press 'q' to quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            cv2.destroyAllWindows()
        else:
            print(f"⚠️ Index {i} opened but didn't return a frame.")
        cap.release()
    else:
        print(f"❌ Camera index {i} is not available.")
