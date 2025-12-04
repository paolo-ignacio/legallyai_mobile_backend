import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic_models.chat_body import ChatBody
from services.search_service import SearchService
from services.sort_source_service import SortSourceService
from services.llm_service import LLMService
from services.extract_text import extract_text_from_bytes
import json
from typing import Dict
import firebase_admin
from firebase_admin import credentials, firestore, storage,initialize_app
from datetime import datetime
import os


app = FastAPI()
# Initialize Firebase Admin SDK
# if not firebase_admin._apps:
#     # prefer env var, fallback to Render secret path
#     sa_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or "/etc/secrets/legallyai-8f1cc-firebase-adminsdk-fbsvc-0dab35fb52.json"
#     cred = credentials.Certificate(sa_path)
#     firebase_admin.initialize_app(cred, {
#         'storageBucket': 'legallyai-8f1cc.firebasestorage.app'
#     })
if not firebase_admin._apps:
    cred = credentials.Certificate("legallyai-8f1cc-firebase-adminsdk-fbsvc-0dab35fb52.json")
    # cred = credentials.Certificate("/etc/secrets/legallyai-8f1cc-firebase-adminsdk-fbsvc-0dab35fb52.json")
    firebase_admin.initialize_app(cred, {
        'storageBucket': 'legallyai-8f1cc.firebasestorage.app'  
    })
bucket = storage.bucket()

db = firestore.client()
conversations: Dict[str, list] = {}

search_service = SearchService()
sort_source_service = SortSourceService()
llm_service = LLMService()

@app.get("/health")
async def health():
    return {"status": "ok"}


async def get_conversation_history(user_id: str, chat_id: str) -> list:
    """Fetch conversation history from Firebase and format it for the LLM."""
    try:
        chat_ref = db.collection("users").document(user_id).collection("chats").document(chat_id)
        chat_doc = chat_ref.get()
        
        if not chat_doc.exists:
            return []

        chat_data = chat_doc.to_dict()
        conversation_history = []
        
        # Get all keys and sort them by their number
        user_messages = sorted([k for k in chat_data.keys() if k.startswith('user')], 
                             key=lambda x: int(x.replace('user', '')))
        assistant_messages = sorted([k for k in chat_data.keys() if k.startswith('assistant')], 
                                 key=lambda x: int(x.replace('assistant', '')))

        # Merge messages in order
        i, j = 0, 0
        while i < len(user_messages) or j < len(assistant_messages):
            if i < len(user_messages):
                conversation_history.append({
                    "role": "user",
                    "content": chat_data[user_messages[i]]
                })
                i += 1
            
            if j < len(assistant_messages):
                conversation_history.append({
                    "role": "assistant",
                    "content": chat_data[assistant_messages[j]]
                })
                j += 1

        return conversation_history
    except Exception as e:
        print(f"Error fetching conversation history: {str(e)}")
        return []

async def get_docu_conversation_history(user_id: str, chat_id: str) -> list:
    """Fetch conversation history from Firebase and format it for the LLM."""
    try:
        chat_ref = db.collection("users").document(user_id).collection("document_chats").document(chat_id)
        chat_doc = chat_ref.get()
        
        if not chat_doc.exists:
            return []

        chat_data = chat_doc.to_dict()
        conversation_history = []
        
        # Get all keys and sort them by their number
        user_messages = sorted([k for k in chat_data.keys() if k.startswith('user')], 
                             key=lambda x: int(x.replace('user', '')))
        assistant_messages = sorted([k for k in chat_data.keys() if k.startswith('assistant')], 
                                 key=lambda x: int(x.replace('assistant', '')))

        # Merge messages in order
        i, j = 0, 0
        while i < len(user_messages) or j < len(assistant_messages):
            if i < len(user_messages):
                conversation_history.append({
                    "role": "user",
                    "content": chat_data[user_messages[i]]
                })
                i += 1
            
            if j < len(assistant_messages):
                conversation_history.append({
                    "role": "assistant",
                    "content": chat_data[assistant_messages[j]]
                })
                j += 1

        return conversation_history
    except Exception as e:
        print(f"Error fetching conversation history: {str(e)}")
        return []
    
async def get_template_conversation_history(user_id: str, chat_id: str) -> list:
    """Fetch conversation history from Firebase and format it for the LLM."""
    try:
        chat_ref = db.collection("users").document(user_id).collection("template_chats").document(chat_id)
        chat_doc = chat_ref.get()
        
        if not chat_doc.exists:
            return []

        chat_data = chat_doc.to_dict()
        conversation_history = []
        
        # Get all keys and sort them by their number
        user_messages = sorted([k for k in chat_data.keys() if k.startswith('user')], 
                             key=lambda x: int(x.replace('user', '')))
        assistant_messages = sorted([k for k in chat_data.keys() if k.startswith('assistant')], 
                                 key=lambda x: int(x.replace('assistant', '')))

        # Merge messages in order
        i, j = 0, 0
        while i < len(user_messages) or j < len(assistant_messages):
            if i < len(user_messages):
                conversation_history.append({
                    "role": "user",
                    "content": chat_data[user_messages[i]]
                })
                i += 1
            
            if j < len(assistant_messages):
                conversation_history.append({
                    "role": "assistant",
                    "content": chat_data[assistant_messages[j]]
                })
                j += 1

        return conversation_history
    except Exception as e:
        print(f"Error fetching conversation history: {str(e)}")
        return []
def get_next_message_index(chat_data: dict) -> int:
    max_index = -1
    for key in chat_data.keys():
        if key.startswith('user') or key.startswith('assistant'):
            try:
                # Extract the numeric part from both user and assistant keys
                index = int(''.join(filter(str.isdigit, key)))
                if index > max_index:
                    max_index = index
            except ValueError:
                continue
    return max_index + 1

@app.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    conversation_id = id(websocket)
    conversations[conversation_id] = []

    try:
        while True:
            try:
                data = await websocket.receive_json()
                query = data.get("query")
                chat_id = data.get("chat_id")
                user_id = data.get("user_id")
        
                # First, sanitize the query using LLM
                sanitized_query = llm_service.sanitize_query(query)
                
                # Fetch conversation history from Firebase
                conversation_history = await get_conversation_history(user_id, chat_id)
                print('context')
                contextual_query = llm_service.create_contextual_query(sanitized_query, conversation_history)
                
                # Get the next message number for both user and assistant
                chat_ref = db.collection("users").document(user_id).collection("chats").document(chat_id)
                chat_doc = chat_ref.get()
                chat_data = chat_doc.to_dict() if chat_doc.exists else {}
                
                # Get next message index starting from 0
                next_index = get_next_message_index(chat_data)
                
                # Save user message to Firebase starting with index 0
                chat_ref.update({
                    f'user{next_index}': query 
                })
                

                # Search vector database with sanitized query
                try:
                    # search_results = search_service.vector_search(sanitized_query)
                    # sorted_results = sort_source_service.sort_sources(sanitized_query, search_results)
                    search_results = search_service.enhanced_search(contextual_query)
                    sorted_results = sort_source_service.sort_sources(contextual_query, search_results)
                except Exception as e:
                    print(f"Search error: {e}")
                    await websocket.send_json({
                        "type": "content",
                        "data": f"Error: {e}",
                        "done": True,
                        "chat_id": chat_id
                    })
                    continue

                await websocket.send_json({
                    "type": "search_result",
                    "data": sorted_results,
                    "done": False,
                    "chat_id": chat_id
                })

                try:
                    response_chunks = list(llm_service.generate_response(
                        sanitized_query, 
                        sorted_results,
                        conversation_history
                    ))

                    full_response = ""
                    for i, chunk in enumerate(response_chunks):
                        is_last_chunk = i == len(response_chunks) - 1
                        full_response += chunk
                        
                        await websocket.send_json({
                            "type": "content",
                            "data": chunk,
                            "done": is_last_chunk,
                            "chat_id": chat_id
                        })

                    if "Error:" in full_response:
                        continue
                    print(full_response)

                    # Save assistant response to Firebase using the same index
                    chat_ref.update({
                        f'assistant{next_index}': full_response
                    })

                except Exception as e:
                    print(f"Response generation error: {e}")
                    await websocket.send_json({
                        "type": "content",
                        "data": "Error: Something happened. Please try again later.",
                        "done": True,
                        "chat_id": chat_id
                    })

            except Exception as e:
                print(f"Message handling error: {e}")
                await websocket.send_json({
                    "type": "content",
                    "data": "Error: Something happened. Please try again later.",
                    "done": True,
                    "chat_id": chat_id
                })
                
    except WebSocketDisconnect:
        print("Client disconnected")
        if conversation_id in conversations:
            del conversations[conversation_id]
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "data": "Error: Something happened. Please try again later.",
                "done": True,
                "chat_id": chat_id
            })
        except:
            pass
        
@app.post("/chat")
def chat_endpoint(body: ChatBody):
    search_results = search_service.vector_search(body.query)
    sorted_results = sort_source_service.sort_sources(body.query, search_results)
    response = llm_service.generate_response(body.query, sorted_results)
    return response





@app.websocket("/ws/upload")
async def websocket_upload_endpoint(websocket: WebSocket):
    print("[UPLOAD] WebSocket connection established.")
    await websocket.accept()
    file_buffer = bytearray()  # Using bytearray for more efficient concatenation
    metadata = None

    try:
        # 1. Receive metadata JSON
        print("[UPLOAD] Waiting for metadata...")
        data = await websocket.receive_text()
        try:
            metadata = json.loads(data)
            print("[UPLOAD] Received metadata:", metadata)
            
            required_fields = ['uid', 'chat_id', 'filename']
            missing_fields = [field for field in required_fields if not metadata.get(field)]
            if missing_fields:
                raise ValueError(f"Missing required metadata: {', '.join(missing_fields)}")
                
        except json.JSONDecodeError as e:
            print("[UPLOAD] Failed to parse metadata:", e)
            await websocket.send_text(json.dumps({
                "status": "error",
                "message": "Invalid metadata format"
            }))
            await websocket.close(code=4000)
            return

        # 2. Receive file bytes
        print("[UPLOAD] Receiving file bytes...")
        total_bytes = 0
        
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=180.0)
                
                # Handle different message types
                if message is None:
                    continue  # Skip None messages
                    
                if isinstance(message, dict):
                    if "bytes" in message and message["bytes"] is not None:
                        chunk = message["bytes"]
                        if chunk == b"__END__":
                            break
                        if isinstance(chunk, bytes):
                            file_buffer.extend(chunk)
                            total_bytes += len(chunk)
                    elif "text" in message and message["text"] == "__END__":
                        break
                elif isinstance(message, bytes):
                    if message == b"__END__":
                        break
                    file_buffer.extend(message)
                    total_bytes += len(message)
                elif isinstance(message, str):
                    if message == "__END__":
                        break
                    # Handle text messages if needed
                    continue
                
                if total_bytes > 0:
                    print(f"[UPLOAD] Received: {total_bytes} bytes total")

            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({
                    "status": "error",
                    "message": "Upload timeout"
                }))
                return
            except Exception as e:
                print(f"[UPLOAD] Error receiving data: {str(e)}")
                await websocket.send_text(json.dumps({
                    "status": "error",
                    "message": f"Error receiving data: {str(e)}"
                }))
                return

        # Check if we received any data
        if total_bytes == 0:
            await websocket.send_text(json.dumps({
                "status": "error",
                "message": "No file data received"
            }))
            return

        # Convert bytearray to bytes for processing
        file_bytes = bytes(file_buffer)
            
        # 3. Process and upload to Firebase Storage
        try:
              
            # Extract text from the file
            print("[UPLOAD] Extracting text from file...")
            extracted_text = await extract_text_from_bytes(
                file_bytes,
                metadata.get('filetype', 'document'),
                metadata.get('extension', '')
            )

            # Generate analysis using LLM
            print("[UPLOAD] Validating and generating analysis...")
            # try:
            #     analysis = llm_service.summarize_text(
            #         extracted_text,
            #         language=metadata.get('language', 'English')
            #     )
                
            #     # Parse the analysis to ensure it's valid JSON
            #     parsed_analysis = json.loads(analysis)
            try:
                analysis = llm_service.summarize_text(
                    extracted_text,
                    language=metadata.get('language', 'English'),
                    include_related_laws=True  # Add this parameter
                )
                
                # Parse the analysis to ensure it's valid JSON
                parsed_analysis = json.loads(analysis)
                
                # Extract document type from recommendations if available
                document_type = "Legal Document"  # Default
                if parsed_analysis.get("recommendations") and len(parsed_analysis["recommendations"]) > 0:
                    first_rec = parsed_analysis["recommendations"][0]
                    if "document is" in first_rec or "document type" in first_rec.lower():
                        document_type = first_rec.split("is", 1)[1].split(".")[0].strip() if "is" in first_rec else document_type
                
                
                
            except ValueError as ve:
                # Handle non-legal document error
                await websocket.send_text(json.dumps({
                    "status": "error",
                    "message": str(ve),
                    "error_type": "validation_error",
                   
                }))
                return
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({
                    "status": "error",
                    "message": "Error: Invalid analysis format",
                    "error_type": "format_error",
                 
                }))
                return

            # Construct the Firebase Storage paths
            filename = metadata.get('filename', 'received_file')
                
           
            response = {
                "status": "success",
                "message": f"Legal document uploaded and analyzed successfully: {filename}",
                "file_info": {
                   
                    "size": total_bytes,
                    "file_name": filename,
                    "file_type": metadata.get('filetype', 'document'),
                    "file_extension": metadata.get('extension', ''),
                    "document_type": document_type,
                 
                },
                "analysis": parsed_analysis,
                "metadata": {
                    "language": metadata.get('language', 'English'),

                    "analyzer_version": "1.0"
                },
                "extracted_text": extracted_text
            
            }
            await websocket.send_text(json.dumps(response))
   
            print("[UPLOAD] Done, closing connection.")
            
        except Exception as e:
            error_msg = f"Error processing and uploading: {str(e)}"
            print(f"[UPLOAD] {error_msg}")
            await websocket.send_text(json.dumps({
                "status": "error",
                "message": error_msg,
                "error_type": "processing_error",
                "file_name": metadata.get('filename', 'unknown_file')
            }))

    except WebSocketDisconnect:
        print("[UPLOAD] Client disconnected")
    except Exception as e:
        print("[UPLOAD] Unexpected error:", str(e))
        try:
            await websocket.send_text(json.dumps({
                "status": "error",
                "message": f"Unexpected error: {str(e)}"
            }))
        except:
            pass
    

@app.websocket("/ws/document_chat")
async def websocket_document_chat_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    conversation_id = id(websocket)
    conversations[conversation_id] = []
    chat_id = None
    try:
        while True:
            try:
                data = await websocket.receive_json()
                query = data.get("query")
                chat_id = data.get("chat_id")
                user_id = data.get("user_id")

                if not all([chat_id, user_id, query]):
                    await websocket.send_json({
                        "type": "error",
                        "data": "Error: Missing required fields (chat_id, user_id, or query)",
                        "done": True,
                        "chat_id": chat_id or "unknown"
                    })
                    continue
               
                # First, sanitize the query using LLM
                
                # Fetch document chat conversation history from Firebase
                conversation_history = await get_docu_conversation_history(user_id, chat_id)

                # Get the next message number for both user and assistant
                chat_ref = db.collection("users").document(user_id).collection("document_chats").document(chat_id)
                chat_doc = chat_ref.get()  # Get the document snapshot
                
                # Use the to_dict() method to get all fields
                chat_data = chat_doc.to_dict() if chat_doc.exists else {}
                
                # Get extracted_text and language from the dictionary
                extracted_text = chat_data.get('extracted_text', '')
                language = chat_data.get('language', 'English')
                
                # Get next message index
                next_index = get_next_message_index(chat_data)
                
                # Save user message to Firebase
                chat_ref.update({
                    f'user{next_index}': query,
                  
                })

                try:
                    response_chunks = list(llm_service.generate_document_response(
                        query=query,
                        extracted_text=extracted_text,
                        language=language,
                        conversation_history=conversation_history
                    ))

                    full_response = ""
                    for i, chunk in enumerate(response_chunks):
                        is_last_chunk = i == len(response_chunks) - 1
                        full_response += chunk
                        
                        await websocket.send_json({
                            "type": "content",
                            "data": chunk,
                            "done": is_last_chunk,
                            "chat_id": chat_id
                        })

                    if "Error:" in full_response:
                        continue

                    # Save assistant response to Firebase (removed duplicate update)
                    chat_ref.update({
                        f'assistant{next_index}': full_response,
                        'timestamp': datetime.utcnow(),
                    })

                except Exception as e:
                    print(f"Response generation error: {e}")
                    await websocket.send_json({
                        "type": "content",
                        "data": "Error: Something happened. Please try again later.",
                        "done": True,
                        "chat_id": chat_id
                    })

            except Exception as e:
                print(f"Message handling error: {e}")
                await websocket.send_json({
                    "type": "content",
                    "data": "Error: Something happened. Please try again later.",
                    "done": True,
                    "chat_id": chat_id
                })
                
    except WebSocketDisconnect:
        print("Client disconnected")
        if conversation_id in conversations:
            del conversations[conversation_id]
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "data": "Error: Something happened. Please try again later.",
                "done": True,
                "chat_id": chat_id
            })
        except:
            pass



@app.websocket("/ws/template_chat")
async def template_chat_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    conversation_id = id(websocket)
    conversations[conversation_id] = []
    chat_id = None
    
    try:
        while True:
            try:
                data = await websocket.receive_json()
                query = data.get("query")
                chat_id = data.get("chat_id")
                user_id = data.get("user_id")

                if not all([chat_id, user_id, query]):
                    await websocket.send_json({
                        "type": "error",
                        "data": "Error: Missing required fields (chat_id, user_id, or query)",
                        "done": True,
                        "chat_id": chat_id or "unknown"
                    })
                    continue
                sanitized_query = llm_service.sanitize_query(query)

                # Get conversation history
                conversation_history = await get_conversation_history(user_id, chat_id)

                contextual_query = llm_service.create_contextual_query(sanitized_query, conversation_history)
                
                # Get next message index
                chat_ref = db.collection("users").document(user_id).collection("template_chats").document(chat_id)
                chat_doc = chat_ref.get()
                chat_data = chat_doc.to_dict() if chat_doc.exists else {}
                next_index = get_next_message_index(chat_data)
                
                # Save user message
                chat_ref.update({
                    f'user{next_index}': query,
                    
                })

                # Search vector database with sanitized query
                try:
                    search_results = search_service.enhanced_search_template(contextual_query)
                    # search_results = search_service.vector_search_template(sanitized_query)
                    sorted_results = sort_source_service.sort_sources(contextual_query, search_results)
                except Exception as e:
                    print(f"Search error: {e}")
                    await websocket.send_json({
                        "type": "content",
                        "data": "Error: Something happened. Please try again later.",
                        "done": True,
                        "chat_id": chat_id
                    })
                    continue

                

                try:
                    response_chunks = list(llm_service.generate_chat_response(
                        contextual_query, 
                        conversation_history,
                        sorted_results,
                    ))

                    full_response = ""
                    for i, chunk in enumerate(response_chunks):
                        is_last_chunk = i == len(response_chunks) - 1
                        full_response += chunk
                        
                        await websocket.send_json({
                            "type": "content",
                            "data": chunk,
                            "done": is_last_chunk,
                            "chat_id": chat_id
                        })

                    if "Error:" in full_response:
                        continue
                    print(full_response)

                    # Save assistant response to Firebase using the same index
                    chat_ref.update({
                        f'assistant{next_index}': full_response
                    })

                except Exception as e:
                    print(f"Response generation error: {e}")
                    await websocket.send_json({
                        "type": "content",
                        "data": "Error: Something happened. Please try again later.",
                        "done": True,
                        "chat_id": chat_id
                    })

            except Exception as e:
                print(f"Message handling error: {e}")
                await websocket.send_json({
                    "type": "content",
                    "data": "Error: Something happened. Please try again later.",
                    "done": True,
                    "chat_id": chat_id
                })
                
    except WebSocketDisconnect:
        print("TEMPLTE_CHAT client disconnected")
        if conversation_id in conversations:
            del conversations[conversation_id]
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "data": "Error: Something happened. Please try again later.",
                "done": True,
                "chat_id": chat_id
            })
        except:
            pass


@app.websocket("/ws/template_ai")

async def websocket_template_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        while True:
            try:
                data = await websocket.receive_json()
                
                if not all(key in data for key in ['type', 'content']):
                    await websocket.send_json({
                        "type": "content",
                        "data": "Error: Missing required fields",
                        "done": True,
                        "mode": data.get('type', 'unknown')  # Include mode even in error
                    })
                    continue

                # Process template using LLM service
                try:
                    response = await llm_service.analyze_template(
                        template_content=data['content'],
                        mode=data['type'],
                        customization_request=data.get('request')
                    )
                    print(response)
                    # Send response with all required fields
                    await websocket.send_json({
                        "type": "content",
                        "data": response,
                        "mode": data['type'],
                        "done": True,
                        
                        "timestamp": data.get('timestamp')
                    })

                except ValueError as ve:
                    await websocket.send_json({
                        "type": "content",
                        "data": f"Error: {str(ve)}",
                        "done": True,
                        "mode": data['type']
                    })

                except Exception as e:
                    print(f"Template processing error: {str(e)}")
                    await websocket.send_json({
                        "type": "content",
                        "data": f"Error: Failed to process template",
                        "done": True,
                        "mode": data['type']
                    })

            except json.JSONDecodeError:
                await websocket.send_json({
                    "type": "content",
                    "data": "Error: Invalid JSON format",
                    "done": True,
                    "mode": "unknown"
                })
                
    except WebSocketDisconnect:
        print("Template AI client disconnected")
    except Exception as e:
        print(f"Template AI WebSocket error: {str(e)}")


@app.websocket("/ws/template_cleaner")
async def websocket_template_cleaner_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        while True:
            try:
                data = await websocket.receive_json()
                
                if not data.get('content'):
                    await websocket.send_json({
                        "status": "error",
                        "message": "Missing content field",
                        "done": True
                    })
                    continue

                template_content = data.get('content')
                
                # Process with your LLM
                try:
                    # Replace remove_chabot_Texts with generate_content
                    response = await llm_service.remove_chatbot_texts(template_content)
                    response_json = json.loads(response)
                    print(response_json)
                    await websocket.send_json({
                        "status": "success", 
                        "data": response_json["content"],
                        "title": response_json["title"],
                        "done": True
                    })
                except Exception as e:
                    print(f"[Template Cleaner] Error: {str(e)}")
                    await websocket.send_json({
                        "status": "error",
                        "message": f"Failed to process template: {str(e)}",
                        "done": True
                    })
            except json.JSONDecodeError:
                # ...existing error handling...
                await websocket.send_json({
                    "status": "error",
                    "message": "Invalid JSON format",
                    "done": True
                })
                
    except WebSocketDisconnect:
        print("Template cleaner client disconnected")        


@app.websocket("/ws/template_suggestion")
async def websocket_template_suggestion_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        while True:
            try:
                data = await websocket.receive_json()
                
                if not data.get('content'):
                    await websocket.send_json({
                        "status": "error",
                        "message": "Missing content field",
                        "done": True
                    })
                    continue

                template_content = data.get('content')
                
                # Process with the new suggestion analyzer
                try:
                    response = await llm_service.analyze_template_for_suggestions(template_content)
                    response_json = json.loads(response)
                    
                    # Check if it's a valid legal template
                    if not response_json.get('is_legal_template', True):
                        print(f"[Template Suggestion] Not a legal template: {response_json.get('reason')}")
                        await websocket.send_json({
                            "status": "error",
                            "is_legal_template": False,
                            "message": response_json.get('reason', 'The provided content is not a legal template.'),
                            "done": True
                        })
                        continue
                    
                    print(f"[Template Suggestion] Analysis complete - Type: {response_json.get('template_type')}")
                    
                    # Print detailed results
                    print("\n" + "="*80)
                    print("[TEMPLATE SUGGESTION RESULT]")
                    print("="*80)
                    print(f"\nTEMPLATE TYPE: {response_json.get('template_type', 'Unknown')}")
                    print(f"\nSUGGESTIONS:\n{response_json.get('suggestions', '')}\n")
                    print("-"*80)
                    print(f"\nNEW TEMPLATE (first 500 chars):\n{response_json.get('new_template', '')[:500]}...\n")
                    print("="*80 + "\n")
                    
                    # Send successful response with suggestions
                    await websocket.send_json({
                        "status": "success",
                        "is_legal_template": True,
                        "template_type": response_json.get("template_type", "Legal Template"),
                        "suggestions": response_json.get("suggestions", ""),
                        "new_template": response_json.get("new_template", ""),
                        "original_template": template_content,
                        "done": True
                    })
                    
                except ValueError as ve:
                    print(f"[Template Suggestion] Validation error: {str(ve)}")
                    await websocket.send_json({
                        "status": "error",
                        "message": str(ve),
                        "done": True
                    })
                    
                except Exception as e:
                    print(f"[Template Suggestion] Processing error: {str(e)}")
                    await websocket.send_json({
                        "status": "error",
                        "message": f"Failed to process template: {str(e)}",
                        "done": True
                    })
                    
            except json.JSONDecodeError:
                await websocket.send_json({
                    "status": "error",
                    "message": "Invalid JSON format",
                    "done": True
                })
                
    except WebSocketDisconnect:
        print("Template suggestion client disconnected")
