from pathlib import Path
import cv2
import os
import testFacenet
from testFacenet import identify_face, enroll_face
import time
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

RECOGNITION_INTERVAL = float(os.getenv("RECOGNITION_INTERVAL",1.0))
last_recognition=0
similarity=0
last_user = None

capture_count = 0
latest_face = None
capture_directory = "training_data"
capture_stack = []
os.makedirs(capture_directory, exist_ok=True)
for person_id in os.listdir(capture_directory):
    person_dir = os.path.join(capture_directory,person_id)
    if not os.path.isdir(person_dir):
        continue
    for filename in os.listdir(person_dir):
        if filename.lower().endswith((".jpg","jpeg","png")):
            image_path = os.path.join(person_dir,filename)
            enroll_face(person_id,image_path)
#Load classifier
model_path = "classifiers/face_detection_yunet_2023mar.onnx"

detector = cv2.FaceDetectorYN.create(
    model_path,
    "",
    (320,320),
    score_threshold=0.8,
    nms_threshold=0.3,
    top_k=5000
)

def addNewUser(face_img):
    root = tk.Tk()
    root.title = "Whose face is this?"
    root.resizable(False,False)
    selected = {"value":None}

    rgb = cv2.cvtColor(face_img,cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    image.thumbnail((300,300))
    photo = ImageTk.PhotoImage(image)
    tk.Label(root,image=photo).pack(padx=15,pady=15)

    tk.Label(
        root,
        text="Who is this?",
        font=("Arial",14,"bold")
    ).pack(pady=5)

    entry = ttk.Entry(root,width=30)
    entry.pack(padx=15,pady=15)
    entry.focus_set()

    def submit():
        name = entry.get().strip()
        if name:
            selected["value"]=name
            root.destroy()
    def cancel():
        root.destroy()
    buttons = tk.Frame(root)
    buttons.pack(pady=10)
    ttk.Button(buttons,text="Save",command=submit).pack(side="left",padx=5)
    ttk.Button(buttons, text="Cancel", command=cancel).pack(side="left", padx=5)
    root.bind("<Return>",lambda event:submit())
    root.mainloop()
    return selected['value']

def getCaptureName():
    if last_user is None:
        print("User must be found to save capture")
    captureDir = os.path.join(capture_directory,str(last_user))
    if not os.path.isdir(captureDir):
        os.mkdir(captureDir)
        print("New dir created for user ",str(last_user))
    index = len(os.listdir(captureDir))
    return os.path.join(captureDir,f"face_{index:03}.jpg"),index

def detectFace(img, found):
    global last_recognition
    global last_user
    global similarity
    current_time = time.time()
    face_img = img.copy()
    height, width = img.shape[:2]

    #Match dimensions
    detector.setInputSize((width,height))

    _,faces=detector.detect(img)

    if faces is None:
        faces=[]
    face_count = len(faces)

    #Face recognition
    if face_count>0:
        if current_time - last_recognition >= RECOGNITION_INTERVAL:
            x, y, w, h = faces[0][:4].astype(int)
            face_crop = img[y:y+h,x:x+w].copy()
            identity,similarity = identify_face(face_crop)
            last_user = identity
            # print("Recognition:",identity,similarity)
            last_recognition = current_time

    if face_count<found:
        # print("Lost face, down to ", face_count)
        found = face_count

    if face_count>found:
        # print("Found face, up to ",face_count)
        found = face_count

    for face in faces:
        #Box time
        x,y,w,h = face[:4].astype(int)

        #Confidence score
        confidence = face[14]

        global latest_face
        latest_face = img[y:y+h,x:x+w].copy()

        #Slap that box down
        cv2.rectangle(
            face_img, #Img to draw on
            (x,y), #Start point
            (x+w,y+h), #End point
            (255,0,0), #Color
            2 #Thickness
        )

        cv2.putText(
            face_img,
            f"{last_user}: {similarity*100:.0f}% match",
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,0,0),
            6,
        )
        cv2.putText(
            face_img,
            f"{last_user}: {similarity*100:.0f}% match",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    return face_img, found, last_user

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not opened. Check configuration.")
    exit()
else:
    print("Camera opened.")

found = 0
capture_count = 0
while True:
    success, frame = camera.read()
    if not success:
        break
    frame=cv2.flip(frame,1)
    frame,found,_ = detectFace(frame,found)
    cv2.imshow("Camera",frame)
    key = cv2.waitKey(1) & 0xff

    if key == ord('c'):
        if latest_face is not None:
            identify_face(frame)
            if found > 0 and last_user is None:
                last_user = addNewUser(latest_face)
            if last_user is not None:
                filename,index = getCaptureName()
                if index>=testFacenet.MAX_EMBEDDINGS:
                    print(f"{last_user} has reached the image limit of {testFacenet.MAX_EMBEDDINGS}")
                else:
                    cv2.imwrite(filename,latest_face)
                    capture_count+=1
                    print("Captured:",filename)
                    capture_stack.append(filename)
            else:
                print("No face captured")
    if key==ord('q'):
        break
    if key==ord('z'):
        if len(capture_stack)>0:
            try:
                print("Removing capture ", capture_stack[-1])
                os.remove(capture_stack[-1])
                #trim stack
                capture_stack = capture_stack[0:len(capture_stack)-1]
                print("Removed")
            except Exception as e:
                print("Failed due to exception:",e)
        else:
            print("No new unenrolled captures exist from this session")
    if key==ord('e'):
        print("Enrolling new images into training data...")
        #Purge capture stack to prevent duplicates
        for file in capture_stack:
            enroll_face(Path(file).parent.name,file)
        capture_stack = []
        print("Enrollment up to date")

camera.release()
cv2.destroyAllWindows()


