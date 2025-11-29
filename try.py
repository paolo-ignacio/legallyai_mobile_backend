from google.cloud import vision
import base64
import sys

def test_document_text(path):
    client = vision.ImageAnnotatorClient()
    with open(path, "rb") as f:
        content = f.read()
    image = {"content": content}
    resp = client.document_text_detection(image=image)
    if resp.error.message:
        raise SystemExit(f"Vision error: {resp.error.message}")
    print("Detected text (first 500 chars):")
    print((resp.full_text_annotation.text or "")[:500])

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_vision_local.py path/to/image.png")
    else:
        test_document_text(sys.argv[1])