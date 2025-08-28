import asyncio
import json
import os
from fastapi import WebSocket, WebSocketDisconnect
import firebase_admin
from firebase_admin import credentials, storage
from datetime import datetime
import pytesseract
from PIL import Image
import io
import pdf2image
import PyPDF2
import docx
import tempfile
pytesseract.pytesseract.tesseract_cmd = r'C:\Users\Admin\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'  # Adjust path as needed
async def extract_text_from_bytes(file_bytes: bytes, file_type: str, extension: str) -> str:
    """Extract text from different file types."""
    try:
        extracted_text = ""
        
        if file_type == 'image':
            # For images, use OCR
            image = Image.open(io.BytesIO(file_bytes))
            extracted_text = pytesseract.image_to_string(image)
            if not extracted_text.strip():
                raise ValueError("No text found in the image")
        elif extension.lower() == 'png':
            # For PNG images, use OCR
            image = Image.open(io.BytesIO(file_bytes))
            extracted_text = pytesseract.image_to_string(image)
            if not extracted_text.strip():
                raise ValueError("No text found in the PNG image")
        elif extension.lower() in ['jpg', 'jpeg']:
            # For JPG/JPEG images, use OCR
            image = Image.open(io.BytesIO(file_bytes))
            extracted_text = pytesseract.image_to_string(image)
            if not extracted_text.strip():
                raise ValueError("No text found in the JPG/JPEG image")
        elif extension.lower() == 'pdf':
            # For PDFs
            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
                temp_file.write(file_bytes)
                temp_file_path = temp_file.name

            try:
                # First try to extract text directly from PDF
                text = ""
                with open(temp_file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        text += page.extract_text() + "\n"
                
                # If no text was extracted, try OCR
                if not text.strip():
                    images = pdf2image.convert_from_path(temp_file_path)
                    for image in images:
                        text += pytesseract.image_to_string(image) + "\n"
                
                extracted_text = text.strip()
                if not extracted_text:
                    raise ValueError("No text found in the PDF")
                
                return extracted_text
            
            finally:
                # Clean up temporary file
                os.unlink(temp_file_path)
                
        elif extension.lower() in ['doc', 'docx']:
            # For Word documents
            with tempfile.NamedTemporaryFile(suffix=f'.{extension}', delete=False) as temp_file:
                temp_file.write(file_bytes)
                temp_file_path = temp_file.name

            try:
                doc = docx.Document(temp_file_path)
                extracted_text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
                if not extracted_text.strip():
                    raise ValueError("No text found in the document")
                return extracted_text
            finally:
                # Clean up temporary file
                os.unlink(temp_file_path)
        
        else:
            raise ValueError("Unsupported file type for text extraction")
            
    except Exception as e:
        print(f"Error extracting text: {str(e)}")
        raise ValueError(f"Error extracting text: {str(e)}")