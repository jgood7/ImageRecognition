
import torch
from facenet_pytorch import InceptionResnetV1
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
import os
from dotenv import load_dotenv
import cv2

# ---------------
# Setup
# ---------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)

model = InceptionResnetV1(
    pretrained='vggface2'
).eval().to(device)
print("Model loaded!")

load_dotenv(".env")
MAX_EMBEDDINGS = int(os.getenv("MAX_EMBEDDINGS",10))
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD",0.8))
RECOGNITION_INTERVAL = float(os.getenv("RECOGNITION_INTERVAL",1.0))

profiles = {}
# --------------
# Preprocessing
# --------------
preprocess = transforms.Compose([
    transforms.Resize((160,160)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5,0.5,0.5],
        std=[0.5,0.5,0.5]
    )
])

# ---------------
# Generate embeddings
# ---------------
def get_embedding(image_path):
    image = Image.open(image_path).convert("RGB")
    tensor = preprocess(image)
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model(tensor)
    return embedding

def get_embedding_from_array(face_img):
    #BGR to RGB
    rgb = cv2.cvtColor(face_img,cv2.COLOR_BGR2RGB)

    image = Image.fromarray(rgb)

    tensor = preprocess(image)
    tensor = tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model(tensor)
    return embedding

# ----------------
# Enroll face embeddings, Add new user if needed
# ----------------
def enroll_face(person_id, image_path):
    #Create if not exists
    if person_id not in profiles:
        profiles[person_id]={
            "embeddings":[]
        }
    embeddings = profiles[person_id]["embeddings"]
    if len(embeddings)>=MAX_EMBEDDINGS:
        print(f"{person_id} has reached the max enrolled images")
        return False
    #Store the new embedding
    embedding = get_embedding(image_path)
    embeddings.append(embedding)
    print(f"Enrolled {person_id}: {len(embeddings)}/{MAX_EMBEDDINGS}")
    return True

# ---------------
# Compare faces
# ---------------
def compare_faces(img_a,img_b):
    embedding_a = get_embedding(img_a)
    embedding_b = get_embedding(img_b)
    similarity = F.cosine_similarity(
        embedding_a,
        embedding_b,
        dim=1
    )
    return similarity.item()

# ----------------
# ID face
# ----------------
def identify_face(face_img):
    #Generate incoming embedding
    new_embedding = get_embedding_from_array(face_img)
    best_match = None
    best_similarity = -1.0

    #Compare against all existing profiles
    for person_id, profile in profiles.items():
        #Now against all embeddings
        for stored_embedding in profile["embeddings"]:
            similarity = F.cosine_similarity(
                new_embedding,
                stored_embedding,
                dim=1
            ).item()

            #If new best, update
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = person_id
    if(best_similarity<MATCH_THRESHOLD):
        return None, best_similarity
    return best_match, best_similarity
# ---------------
# Test
# ---------------
if __name__=="__main__":
    image_a = "training_data/Josh/face_000.jpg"
    image_b = "training_data/Josh/face_001.jpg"
    image_c = "training_data/Shane/face_000.png"

    enroll_face("Josh",image_a)
    enroll_face("Josh",image_b)
    # enroll_face("Shane",image_c)

    match, confidence = identify_face(
        image_c
    )
    print("Best match:", match)
    print("Similarity:", confidence)