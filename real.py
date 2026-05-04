import cv2
from ultralytics import YOLO
import torch
import smtplib
import pygame
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
# Initialize pygame for the alarm sound
pygame.mixer.init()
alarm_sound = "alarm.wav"
# Function to send email alerts with a snapshot
def send_email_alert_with_snapshot(snapshot_path):
    sender_email = "beastbackupacc1@gmail.com"
    receiver_email = "beastbackupacc1@gmail.com"
    password = "avfn ihvr wjda cyhj"

    # Setup email content
    subject = "Fire Detected Alert!"
    body = "Fire has been detected by the system. Please take necessary action immediately. Attached is a snapshot of the detected fire."
    message = MIMEMultipart()
    message["From"] = sender_email
    message["To"] = receiver_email
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain"))

    # Attach the snapshot image
    with open(snapshot_path, "rb") as attachment:
        part = MIMEBase("application", "octet-stream")
        part.set_payload(attachment.read())
        encoders.encode_base64(part)
        part.add_header(
            "Content-Disposition",
            f"attachment; filename={snapshot_path}",
        )
        message.attach(part)

    # Send the email
    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, password)
        server.sendmail(sender_email, receiver_email, message.as_string())
        server.quit()
        print("Email with snapshot sent successfully!")
    except Exception as e:
        print(f"Failed to send email alert: {e}")

# Load the YOLOv8 model
model = YOLO("runs/detect/train9/weights/best.pt")

# Open the video file
video_capture = cv2.VideoCapture(0)

# Get video frame dimensions
frame_width = int(video_capture.get(3))
frame_height = int(video_capture.get(4))

# Define the codec and create a VideoWriter object to save the output video
output_path = "output_video.avi"
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(output_path, fourcc, 30, (frame_width, frame_height))

fire_detected = False

with torch.no_grad():
    while True:
        ret, frame = video_capture.read()

        if not ret:
            break

        # Perform object detection using YOLOv8 on the current frame
        results = model(source=frame)
        res_plotted = results[0].plot()

        # Check if fire is detected
        detected_classes = results[0].boxes.cls if results[0].boxes else []
        if 0 in detected_classes:  # Assuming '0' is the class ID for fire
            print("Fire detected!")
            if not fire_detected:
                # Save the snapshot
                snapshot_path = "fire_detected_snapshot.jpg"
                cv2.imwrite(snapshot_path, frame)

                # Send email with the snapshot
                send_email_alert_with_snapshot(snapshot_path)
                fire_detected = True
                # Play the alarm sound
                pygame.mixer.music.load(alarm_sound)
                pygame.mixer.music.play()

        # Convert the plotted result to BGR format for displaying with OpenCV
        res_bgr = cv2.cvtColor(res_plotted, cv2.COLOR_RGB2BGR)

        # Display the frame with detected objects
        cv2.imshow("Video Prediction", res_bgr)

        # Write the frame to the output video
        out.write(res_bgr)

        # Press 'q' to exit the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release the video capture and output objects
video_capture.release()
out.release()

# Stop the alarm if still playing
pygame.mixer.music.stop()
# Close all OpenCV windows
cv2.destroyAllWindows()
