import face_recognition
import cv2
import numpy as np
from openpyxl import Workbook, load_workbook
from datetime import datetime
import os

# Initialize video capture
video_capture = cv2.VideoCapture(0)

# Load reference images and encode faces
known_face_encodings = []
known_face_names = []

images = {
    "Nani": "images/DSC_0884.JPG",
    "Siri": "images/siri.jpg",
    "Likitha": "images/Likhitha.jpg",
    
}

for name, image_path in images.items():
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if encodings:  # Check if any faces are found
        known_face_encodings.append(encodings[0])
        known_face_names.append(name)
    else:
        print(f"No face detected in {image_path}. Skipping.")

# Initialize attendance tracking
attendance_file = "attendance.xlsx"
if not os.path.exists(attendance_file):
    # Create a new workbook if not exists
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Name", "Date", "Time"])
    workbook.save(attendance_file)

def mark_attendance(name):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")
    workbook = load_workbook(attendance_file)
    sheet = workbook.active

    # Check if the person is already marked for the day
    for row in sheet.iter_rows(values_only=True):
        if row[0] == name and row[1] == date:
            return  # Already marked

    # Mark attendance
    sheet.append([name, date, time])
    workbook.save(attendance_file)

# Face recognition from live camera feed
while True:
    ret, frame = video_capture.read()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Find all face locations and encodings in the frame
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        # Compare faces and find matches
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)

        if matches[best_match_index]:
            name = known_face_names[best_match_index]
            mark_attendance(name)

            # Draw rectangle and name on the face
            top, right, bottom, left = face_location
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Display the video feed
    cv2.imshow("Attendance System", frame)

    # Quit with 'q' key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
video_capture.release()
cv2.destroyAllWindows()
