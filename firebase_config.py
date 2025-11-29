# import firebase_admin
# from firebase_admin import credentials, storage
# import os
# from datetime import datetime


# # Initialize Firebase Admin
# cred = credentials.Certificate("path/to/your/serviceAccountKey.json")
# firebase_admin.initialize_app(cred, {
#     'storageBucket': 'your-project-id.appspot.com'
# })

# bucket = storage.bucket()

# async def upload_to_firebase_storage(file_data: bytes, metadata: dict) -> str:
#     try:
#         # Extract metadata
#         uid = metadata.get('uid')
#         chat_id = metadata.get('chat_id')
#         filename = metadata.get('filename')
        
#         if not all([uid, chat_id, filename]):
#             raise ValueError("Missing required metadata: uid, chat_id, or filename")

#         # Create the storage path
#         storage_path = f"user_documents/{uid}/{chat_id}/{filename}"
        
#         # Create a new blob and upload the file data
#         blob = bucket.blob(storage_path)
        
#         # Set metadata
#         blob.metadata = {
#             'contentType': f"{'image' if metadata['filetype'] == 'image' else 'application'}/{metadata['extension']}",
#             'language': metadata.get('language', 'English'),
#             'uploadTime': datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S'),
#             'fileType': metadata['filetype']
#         }

#         # Upload the file
#         blob.upload_from_string(
#             file_data,
#             content_type=f"{'image' if metadata['filetype'] == 'image' else 'application'}/{metadata['extension']}"
#         )

#         # Make the blob publicly accessible (optional - remove if you want private access)
#         blob.make_public()

#         return blob.public_url

#     except Exception as e:
#         raise Exception(f"Firebase Storage upload failed: {str(e)}")