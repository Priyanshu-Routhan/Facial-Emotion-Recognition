import tkinter as tk
from tkinter import messagebox
import cv2
import os
import numpy as np

# Paths
dataset_path = "dataset"
model_path = "trainer.yml"

# Function to capture and save face images
def capture_images():
    user_name = user_name_entry.get().strip()
    if not user_name:
        messagebox.showerror("Error", "Please enter a User Name.")
        return

    if not os.path.exists(dataset_path):
        os.makedirs(dataset_path)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cam = cv2.VideoCapture(0)

    count = 0
    messagebox.showinfo("Instructions", "Look at the camera. Click OK after each photo is taken to proceed.")

    while count < 20:  # Capture at least 20 images
        ret, frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))

        for (x, y, w, h) in faces:
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, (200, 200))  # Resize the face image to standard size
            file_name = f"{dataset_path}/User.{user_name}.{count + 1}.jpg"
            cv2.imwrite(file_name, face_img)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            # Show the frame with the captured face
            cv2.imshow("Capturing Images", frame)

            # Wait for the user to confirm via OK button
            messagebox.showinfo("Image Captured", f"Photo {count + 1} captured successfully. Click OK to take the next photo.")
            count += 1
            break  # Capture only one face per frame

    cam.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Success", "Face capture completed!")
    train_model()

# Function to train the model
def train_model():
    # Check if dataset directory exists and contains .jpg files
    if not os.path.exists(dataset_path) or not any(file.endswith(".jpg") for file in os.listdir(dataset_path)):
        result = messagebox.askyesno("No Data Found", "No data available to train the model. Would you like to capture photos now?")
        if result:  # User clicked "Yes"
            capture_images()
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, labels = [], []
    label_to_name = {}

    for image_name in os.listdir(dataset_path):
        if image_name.endswith(".jpg"):
            image_path = os.path.join(dataset_path, image_name)
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            label = image_name.split(".")[1]  # Extract user name
            face = img
            faces.append(face)

            if label not in label_to_name:
                label_to_name[len(label_to_name)] = label  # Map label ID to user name
            labels.append(list(label_to_name.keys())[-1])

    if not faces or not labels:
        messagebox.showerror("Error", "No valid data for training. Ensure dataset is populated with images.")
        return

    recognizer.train(faces, np.array(labels))
    recognizer.save(model_path)

    # Save the name-to-label mapping
    with open(f"{dataset_path}/labels.txt", "w") as f:
        for label_id, name in label_to_name.items():
            f.write(f"{label_id},{name}\n")

    messagebox.showinfo("Success", "Model trained successfully!")

# Function to recognize faces
def recognize_faces():
    # Check if dataset exists and contains data
    if not os.path.exists(dataset_path) or not any(file.endswith(".jpg") for file in os.listdir(dataset_path)):
        messagebox.showerror("Error", "No dataset present. Please capture photos first.")
        return

    if not os.path.exists(model_path):
        messagebox.showerror("Error", "No trained model found. Please train the model first.")
        return

    labels_file = f"{dataset_path}/labels.txt"
    if not os.path.exists(labels_file):
        messagebox.showerror("Error", "Labels file not found. Please train the model first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_path)

    # Load label-to-name mapping
    label_to_name = {}
    with open(labels_file, "r") as f:
        for line in f:
            label_id, name = line.strip().split(",")
            label_to_name[int(label_id)] = name

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    cam = cv2.VideoCapture(0)

    messagebox.showinfo("Instructions", "Look at the camera to recognize your face.")
    while True:
        ret, frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))

        for (x, y, w, h) in faces:
            face = gray[y:y + h, x:x + w]
            label_id, confidence = recognizer.predict(face)
            if confidence < 50:  # Adjust threshold to 50 for better accuracy
                name = label_to_name.get(label_id, "Unknown")
                label = f"{name}"  # Display only the name
                color = (0, 255, 0)
            else:
                label = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Recognizing Faces", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # Escape key to exit
            break

    cam.release()
    cv2.destroyAllWindows()

# Create the UI
root = tk.Tk()
root.title("Face Recognition System")

# Set window to full screen
root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}")

# Apply background color
root.configure(bg="#2E86C1")

# Labels and Entry for User Name
tk.Label(root, text="Face Recognition System", font=("Helvetica", 24, "bold"), bg="#2E86C1", fg="white").pack(pady=20)
tk.Label(root, text="Enter User Name:", font=("Helvetica", 16), bg="#2E86C1", fg="white").pack(pady=10)

user_name_entry = tk.Entry(root, font=("Helvetica", 16), justify="center", width=30)
user_name_entry.pack(pady=20)

# Buttons for Capture, Train, and Recognize
capture_button = tk.Button(root, text="Capture Photos", font=("Helvetica", 16), bg="#1E8449", fg="white", command=capture_images)
capture_button.pack(pady=20)

recognize_button = tk.Button(root, text="Recognize Face", font=("Helvetica", 16), bg="#C0392B", fg="white", command=recognize_faces)
recognize_button.pack(pady=20)

# Run the GUI
root.mainloop()
