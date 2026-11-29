import cv2
import gradio as gr
import numpy as np

def detect_faces(image):
    if image is None:
        return None, "Please upload an image."

    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            img,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    result = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return result, f"Detected {len(faces)} face(s)."

demo = gr.Interface(
    fn=detect_faces,
    inputs=gr.Image(type="pil", label="Upload Your Image"),
    outputs=[
        gr.Image(type="numpy", label="Detected Faces"),
        gr.Textbox(label="Detection Result")
    ],
    title="AI Face Detection",
    description="Upload an image to detect faces using OpenCV."
)

if __name__ == "__main__":
    demo.launch()
