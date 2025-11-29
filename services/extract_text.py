import asyncio
import json
import os
from datetime import datetime
import pytesseract
from PIL import Image, ImageEnhance
import io
import pdf2image
import PyPDF2
import docx
import tempfile

# Configure Tesseract path
# pytesseract.pytesseract.tesseract_cmd = r'C:\Users\Admin\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'
tess_cmd = os.environ.get("TESSERACT_CMD")
if tess_cmd:
    tess_cmd = tess_cmd.strip("'\"")
    pytesseract.pytesseract.tesseract_cmd = tess_cmd
def _enhance_image_for_ocr(image: Image.Image) -> Image.Image:
    """Enhance image for better OCR results"""
    try:
        # Convert to grayscale
        image = image.convert('L')
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2.0)
        
        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(2.0)
        
        return image
    except Exception as e:
        print(f"Warning: Image enhancement failed: {e}")
        return image

def _ocr_with_config(image: Image.Image) -> str:
    """Perform OCR with optimized settings for legal documents"""
    try:
        config = r'--oem 3 --psm 1 -l eng+fil -c preserve_interword_spaces=1'
        return pytesseract.image_to_string(
            image,
            config=config,
            lang='eng+fil'  # Supports both English and Filipino
        )
    except Exception as e:
        print(f"Warning: OCR with config failed: {e}")
        # Fallback to basic OCR
        return pytesseract.image_to_string(image)

async def extract_text_from_bytes(file_bytes: bytes, file_type: str, extension: str) -> str:
    """Extract text from different file types."""
    try:
        if file_type == 'image' or extension.lower() in ['png', 'jpg', 'jpeg']:
            # Load and process image
            image = Image.open(io.BytesIO(file_bytes))
            
            # Try enhanced OCR first
            enhanced_image = _enhance_image_for_ocr(image)
            extracted_text = _ocr_with_config(enhanced_image)
            
            # If enhanced OCR fails, try regular OCR
            if not extracted_text or not extracted_text.strip():
                extracted_text = pytesseract.image_to_string(image)
            
            if not extracted_text.strip():
                raise ValueError(
                    "No text could be extracted from the image. "
                    "Please ensure the image is clear and contains visible text. "
                    "For best results: \n"
                    "1. Use high-resolution images\n"
                    "2. Ensure good lighting and contrast\n"
                    "3. Avoid skewed or rotated text"
                )
            
            # Basic validation for legal document content
            legal_markers = ['republic act', 'republic of', 'congress', 'senate', 
                           'section', 'article', 'pursuant to', 'law', 'regulation']
            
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
                # First try to extract text directly from PDF
                text = ""
                with open(temp_file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        extracted = page.extract_text()
                        if extracted:
                            text += extracted + "\n"
                
                # If no text was extracted, try OCR
                if not text.strip():
                    print("[INFO] No text extracted directly from PDF, attempting OCR...")
                    images = pdf2image.convert_from_path(temp_file_path)
                    for image in images:
                        # Try enhanced OCR for each page
                        enhanced_image = _enhance_image_for_ocr(image)
                        page_text = _ocr_with_config(enhanced_image)
                        if not page_text.strip():
                            page_text = pytesseract.image_to_string(image)
                        text += page_text + "\n"
                
                extracted_text = text.strip()
                if not extracted_text:
                    raise ValueError("No text could be extracted from the PDF")
                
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
        if "tesseract is not installed" in error_msg.lower():
            raise ValueError(
                "OCR engine (Tesseract) is not properly configured. "
                "Please ensure Tesseract is installed and the path is correct."
            )
        elif "image" in error_msg.lower():
            raise ValueError(
                "Could not process the image. Please ensure it's a valid image file "
                "and try again with a clearer image."
            )
        else:
            print(f"Error extracting text: {error_msg}")
            raise ValueError(f"Error extracting text: {error_msg}")
