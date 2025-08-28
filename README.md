# LegallyAI Backend

A FastAPI-based backend service for legal document processing and AI-powered legal assistance.

## Features

- 📄 Document text extraction (PDF, DOCX, Images)
- 💬 AI-powered legal chat
- 📝 Legal template generation and customization
- 🔍 Vector-based document search
- 🔄 Real-time WebSocket communication

## Prerequisites

- Python 3.11 or higher
- Tesseract OCR ([Download](https://github.com/UB-Mannheim/tesseract/wiki))
- Firebase account and service key
- Pinecone account
- Google Cloud (Gemini) API key

## Setup

1. **Clone the Repository**

```bash
git clone https://github.com/paolo-ignacio/legallyai_mobile_backend.git
cd legallyai/server
```

2. **Create Virtual Environment**

```bash / Visual Studio code terminal/ else if does not work see google
python -m venv venv
```

3. **Activate Virtual Environment**

```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

4. **Install Dependencies**

```bash
pip install -r requirements.txt
```

5. **Configure Environment Variables**
   Create a `.env` file in the server directory:

```env
GEMINI_API_KEY=your_gemini_key
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=your_index_name
```

6. **Firebase Setup**

- Place your Firebase service account key (`legally-ai3-firebase-adminsdk-fbsvc-790622b007.json`) in the server directory
- Update Firebase configuration in `firebase_config.py` if needed

7. **Configure Tesseract**
   Update the Tesseract path in `services/extract_text.py`:

```python
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

Change the directory in 'services/extract_text.py'

```

## Running the Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Visual Studio Code terminal run
fastapi run main.py
```

## API Endpoints

### WebSocket Endpoints

- `/ws/chat` - Legal chat with vector search
- `/ws/chat_v2` - Enhanced legal chat with template generation
- `/ws/template_ai` - Template analysis and customization
- `/ws/upload` - Document upload and processing
- `/ws/document_chat` - Document-specific chat

## Project Structure

```
server/
├── main.py              # Main FastAPI application
├── requirements.txt     # Python dependencies
├── .env                # Environment variables
├── README.md           # This file
└── services/           # Service modules
    ├── extract_text.py    # Text extraction service
    ├── llm_service.py     # LLM service
    ├── search_service.py  # Vector search service
    └── ...
```

## Error Handling

The server includes comprehensive error handling for:

- File processing errors
- API connection issues
- Invalid requests
- Authentication errors

## Troubleshooting

1. **Tesseract Error**

   - Verify Tesseract is installed
   - Check path in `extract_text.py`
   - Try running Tesseract from command line

2. **Firebase Connection**

   - Verify service account key presence
   - Check Firebase project settings
   - Ensure proper permissions

3. **API Key Issues**
   - Verify all keys in `.env`
   - Check API quotas
   - Ensure proper key permissions
