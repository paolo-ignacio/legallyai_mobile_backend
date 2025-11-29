# import asyncio
# import json
# import os
# from datetime import datetime
# import pytesseract
# from PIL import Image, ImageEnhance
# import io
# import pdf2image
# import PyPDF2
# import docx
# import tempfile

# # Configure Tesseract path
# # pytesseract.pytesseract.tesseract_cmd = r'C:\Users\Admin\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'

# def _enhance_image_for_ocr(image: Image.Image) -> Image.Image:
#     """Enhance image for better OCR results"""
#     try:
#         # Convert to grayscale
#         image = image.convert('L')
        
#         # Enhance contrast
#         enhancer = ImageEnhance.Contrast(image)
#         image = enhancer.enhance(2.0)
        
#         # Enhance sharpness
#         enhancer = ImageEnhance.Sharpness(image)
#         image = enhancer.enhance(2.0)
        
#         return image
#     except Exception as e:
#         print(f"Warning: Image enhancement failed: {e}")
#         return image

# def _ocr_with_config(image: Image.Image) -> str:
#     """Perform OCR with optimized settings for legal documents"""
#     try:
#         config = r'--oem 3 --psm 1 -l eng+fil -c preserve_interword_spaces=1'
#         return pytesseract.image_to_string(
#             image,
#             config=config,
#             lang='eng+fil'  # Supports both English and Filipino
#         )
#     except Exception as e:
#         print(f"Warning: OCR with config failed: {e}")
#         # Fallback to basic OCR
#         return pytesseract.image_to_string(image)

# async def extract_text_from_bytes(file_bytes: bytes, file_type: str, extension: str) -> str:
#     """Extract text from different file types."""
#     try:
#         if file_type == 'image' or extension.lower() in ['png', 'jpg', 'jpeg']:
#             # Load and process image
#             image = Image.open(io.BytesIO(file_bytes))
            
#             # Try enhanced OCR first
#             enhanced_image = _enhance_image_for_ocr(image)
#             extracted_text = _ocr_with_config(enhanced_image)
            
#             # If enhanced OCR fails, try regular OCR
#             if not extracted_text or not extracted_text.strip():
#                 extracted_text = pytesseract.image_to_string(image)
            
#             if not extracted_text.strip():
#                 raise ValueError(
#                     "No text could be extracted from the image. "
#                     "Please ensure the image is clear and contains visible text. "
#                     "For best results: \n"
#                     "1. Use high-resolution images\n"
#                     "2. Ensure good lighting and contrast\n"
#                     "3. Avoid skewed or rotated text"
#                 )
            
#             # Basic validation for legal document content
#             legal_markers = ['republic act', 'republic of', 'congress', 'senate', 
#                            'section', 'article', 'pursuant to', 'law', 'regulation']
            
#             if any(marker in extracted_text.lower() for marker in legal_markers):
#                 print("[INFO] Legal document markers found in text")
#             else:
#                 print("[WARN] No legal document markers found in extracted text")
            
#             return extracted_text.strip()
    
#         elif extension.lower() == 'pdf':
#             with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
#                 temp_file.write(file_bytes)
#                 temp_file_path = temp_file.name

#             try:
#                 # First try to extract text directly from PDF
#                 text = ""
#                 with open(temp_file_path, 'rb') as file:
#                     pdf_reader = PyPDF2.PdfReader(file)
#                     for page in pdf_reader.pages:
#                         extracted = page.extract_text()
#                         if extracted:
#                             text += extracted + "\n"
                
#                 # If no text was extracted, try OCR
#                 if not text.strip():
#                     print("[INFO] No text extracted directly from PDF, attempting OCR...")
#                     images = pdf2image.convert_from_path(temp_file_path)
#                     for image in images:
#                         # Try enhanced OCR for each page
#                         enhanced_image = _enhance_image_for_ocr(image)
#                         page_text = _ocr_with_config(enhanced_image)
#                         if not page_text.strip():
#                             page_text = pytesseract.image_to_string(image)
#                         text += page_text + "\n"
                
#                 extracted_text = text.strip()
#                 if not extracted_text:
#                     raise ValueError("No text could be extracted from the PDF")
                
#                 return extracted_text
            
#             finally:
#                 try:
#                     os.unlink(temp_file_path)
#                 except Exception as e:
#                     print(f"Warning: Failed to delete temporary file: {e}")
                
#         elif extension.lower() in ['doc', 'docx']:
#             with tempfile.NamedTemporaryFile(suffix=f'.{extension}', delete=False) as temp_file:
#                 temp_file.write(file_bytes)
#                 temp_file_path = temp_file.name

#             try:
#                 doc = docx.Document(temp_file_path)
#                 extracted_text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
#                 if not extracted_text.strip():
#                     raise ValueError("No text found in the document")
#                 return extracted_text.strip()
            
#             finally:
#                 try:
#                     os.unlink(temp_file_path)
#                 except Exception as e:
#                     print(f"Warning: Failed to delete temporary file: {e}")
        
#         else:
#             raise ValueError(f"Unsupported file type: {extension}")
            
#     except Exception as e:
#         error_msg = str(e)
#         if "tesseract is not installed" in error_msg.lower():
#             raise ValueError(
#                 "OCR engine (Tesseract) is not properly configured. "
#                 "Please ensure Tesseract is installed and the path is correct."
#             )
#         elif "image" in error_msg.lower():
#             raise ValueError(
#                 "Could not process the image. Please ensure it's a valid image file "
#                 "and try again with a clearer image."
#             )
#         else:
#             print(f"Error extracting text: {error_msg}")
#             raise ValueError(f"Error extracting text: {error_msg}")
import io
import os
import tempfile
from datetime import datetime
from typing import Optional

from PIL import Image, ImageEnhance
import pdf2image
import PyPDF2
import docx

# Removed pytesseract usage — Google Vision API used for all OCR processing.
# Vision client is imported lazily inside functions to avoid import-time failures
# if the package is not installed during local edits.

def _image_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()
def _get_vision_client():
    try:
        # try both import styles used by different google-cloud-vision versions
        try:
            from google.cloud import vision_v1 as vision
        except Exception:
            from google.cloud import vision
        return vision.ImageAnnotatorClient()
    except Exception as e:
        raise RuntimeError("google-cloud-vision is required for OCR but is not available: " + str(e))

    

def _vision_ocr_bytes(content_bytes: bytes) -> str:
    """Use Google Cloud Vision document_text_detection on raw image bytes."""
    try:
        client = _get_vision_client()
        # image object shape accepted by both vision and vision_v1
        image = {"content": content_bytes}
        response = client.document_text_detection(image=image)
        if hasattr(response, "error") and response.error and getattr(response.error, "message", None):
            print(f"[WARN] Vision API error: {response.error.message}")
            return ""
        # some versions return full_text_annotation, some return full_text_annotation.text
        if hasattr(response, "full_text_annotation") and getattr(response.full_text_annotation, "text", None):
            return response.full_text_annotation.text or ""
        # fallback: try text_annotations
        if getattr(response, "text_annotations", None):
            return response.text_annotations[0].description if response.text_annotations else ""
        return ""
    except Exception as e:
        print(f"[WARN] Vision OCR failed: {e}")
        return ""
def _enhance_image_for_ocr(image: Image.Image) -> Image.Image:
    """Enhance image for better OCR results"""
    try:
        image = image.convert('L')
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2.0)
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(2.0)
        return image
    except Exception as e:
        print(f"Warning: Image enhancement failed: {e}")
        return image

def _ocr_with_config(image: Image.Image) -> str:
    """
    Perform OCR using Google Cloud Vision; raise informative error if Vision is not available
    or returns no text. Function preserves previous flow/format of returned text.
    """
    try:
        img_bytes = _image_to_bytes(image, fmt="PNG")
        text = _vision_ocr_bytes(img_bytes)
        if text and text.strip():
            return text
        # If Vision returned empty, return empty string (caller will handle)
        return ""
    except RuntimeError as re:
        # Vision client not available or credentials missing
        raise ValueError(
            "Google Cloud Vision client unavailable. Install google-cloud-vision and set "
            "GOOGLE_APPLICATION_CREDENTIALS or provide a mounted secret. Error: " + str(re)
        )
    except Exception as e:
        print(f"Warning: OCR with Vision failed: {e}")
        return ""

async def extract_text_from_bytes(file_bytes: bytes, file_type: str, extension: str) -> str:
    """Extract text from different file types using Google Cloud Vision for OCR."""
    try:
        if file_type == 'image' or extension.lower() in ['png', 'jpg', 'jpeg']:
            image = Image.open(io.BytesIO(file_bytes))
            enhanced_image = _enhance_image_for_ocr(image)
            extracted_text = _ocr_with_config(enhanced_image)
            if not extracted_text or not extracted_text.strip():
                raise ValueError(
                    "No text could be extracted from the image via Google Vision. "
                    "Ensure Vision credentials are provided or the image contains readable text."
                )

            # Basic validation for legal document content (keeps previous behavior)
            legal_markers = [
                'republic act', 'republic of', 'congress', 'senate',
                'section', 'article', 'pursuant to', 'law', 'regulation'
            ]
            if any(marker in extracted_text.lower() for marker in legal_markers):
                print("[INFO] Legal document markers found in text")
            else:
                print("[WARN] No legal document markers found in extracted text")
            return extracted_text.strip()

        elif extension.lower() == 'pdf':
            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
                temp_file.write(file_bytes)
                temp_file_path = temp_file.name

            try:
                # First attempt text extraction via PyPDF2 (preserves original behavior)
                text = ""
                with open(temp_file_path, 'rb') as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    for page in pdf_reader.pages:
                        extracted = page.extract_text()
                        if extracted:
                            text += extracted + "\n"

                # If no text extracted, perform OCR on each page using Vision
                if not text.strip():
                    print("[INFO] No text extracted directly from PDF, attempting OCR using Google Vision...")
                    images = pdf2image.convert_from_path(temp_file_path)
                    for image in images:
                        enhanced_image = _enhance_image_for_ocr(image)
                        page_text = _ocr_with_config(enhanced_image)
                        if not page_text.strip():
                            # If Vision returns empty for a page, continue - keep overall behavior
                            print("[WARN] Vision returned no text for a PDF page")
                        text += page_text + "\n"

                extracted_text = text.strip()
                if not extracted_text:
                    raise ValueError("No text could be extracted from the PDF (PyPDF2 and Vision both returned no text).")
                return extracted_text

            finally:
                try:
                    os.unlink(temp_file_path)
                except Exception as e:
                    print(f"Warning: Failed to delete temporary file: {e}")

        elif extension.lower() in ['doc', 'docx']:
            with tempfile.NamedTemporaryFile(suffix=f'.{extension}', delete=False) as temp_file:
                temp_file.write(file_bytes)
                temp_file_path = temp_file.name

            try:
                doc = docx.Document(temp_file_path)
                extracted_text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                if not extracted_text.strip():
                    raise ValueError("No text found in the document")
                return extracted_text.strip()
            finally:
                try:
                    os.unlink(temp_file_path)
                except Exception as e:
                    print(f"Warning: Failed to delete temporary file: {e}")

        else:
            raise ValueError(f"Unsupported file type: {extension}")

    except Exception as e:
        error_msg = str(e)
        # keep helpful messages similar in intent to previous tesseract-related messages
        if "Google Cloud Vision client unavailable" in error_msg or "credentials" in error_msg.lower():
            raise ValueError(
                "OCR engine (Google Cloud Vision) is not properly configured. "
                "Provide service account credentials via GOOGLE_APPLICATION_CREDENTIALS or Render secret file."
            )
        elif "image" in error_msg.lower():
            raise ValueError(
                "Could not process the image. Please ensure it's a valid image file and try again with a clearer image."
            )
        else:
            print(f"Error extracting text: {error_msg}")
            raise ValueError(f"Error extracting text: {error_msg}")