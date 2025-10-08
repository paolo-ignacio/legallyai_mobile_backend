import json
from typing import List, Dict, Generator
import google.generativeai as genai
from config import Settings
from .conversation_manager import ConversationManager

settings = Settings()

class LLMService:
    def __init__(self):
        try:
            print("[LLM] Initializing LLM Service...")
            if not settings.GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY is not set")
                
            genai.configure(api_key=settings.GEMINI_API_KEY)
            
            # Initialize model with default configuration
            self.model = genai.GenerativeModel(
                "gemma-3-27b-it",
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                    top_p=0.8,
                    top_k=40,
                    max_output_tokens=2048,
                )
            )
            
            self.conversation_manager = ConversationManager()
            print("[LLM] LLM Service initialized successfully")
            
        except Exception as e:
            print(f"[ERROR] Failed to initialize LLM Service: {str(e)}")
            raise
    def generate_response(self, query: str, search_results: List[dict], conversation_history: List[dict]):
        try:
            print("[LLM] Preparing context and prompt...")
            context_text = "\n\n".join([
                f"{result['act_type']} No. {result['act_number']} ({result['approval_date']})\n"
                f"Content: {result['content']}"
                for result in search_results
            ])

            conversation_context = "\n".join([
                f"{msg['role'].title()}: {msg['content']}"
                for msg in conversation_history[:-1]
            ])

            full_prompt = f"""
            Previous conversation:
            {conversation_context}
            Context from knowledge base: 
            {context_text if search_results else ""}

            Current query: {query}

            Instructions for Response:
            You are a legal assistant providing information about laws and legal concepts.
            Focus on giving factual, objective information from the provided context.
            
            1. If asked about specific laws:
            - Use only information from the provided legal document context
            - If the law isn't in the context, say "I don't have information about that specific law in my database"
            
            2. If asked about legal concepts:
            - For example, what is a law? Explain.
            - Provide clear, factual explanations
            - Use simple language
            - Stay neutral and objective
            
            3. If the query isn't law-related:
            - Respond with "Sorry, I can only assist with law-related queries such as explaining legal terms or the provisions of certain laws in the Philippines and I am not able to provide legal advice."
            
            FORMATTING RULES:
            - Do not use asterisks (*) for emphasis or bullets
            - Use plain text without markdown formatting
            - Use regular dashes (-) for bullet points
            - Use numbers (1., 2., etc.) for numbered lists
            - Use plain quotes for quotations
            - Do not use any special formatting characters
            Response:
            """

            print("[LLM] Generating response...")
            
            # First try without streaming
            try:
                response = self.model.generate_content(
                    full_prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.7,
                        top_p=0.8,
                        top_k=40,
                        max_output_tokens=2048,
                    )
                )
                
                if hasattr(response, 'text') and response.text:
                    yield response.text
                    return
                
            except Exception as non_stream_error:
                print(f"[ERROR] Non-streaming attempt failed: {str(non_stream_error)}")
                # Continue to streaming attempt if non-streaming fails
            
            # Try with streaming if non-streaming failed
            print("[LLM] Attempting with streaming...")
            response = self.model.generate_content(
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                    top_p=0.8,
                    top_k=40,
                    max_output_tokens=2048,
                ),
                stream=True
            )

            full_response = ""
            for chunk in response:
                try:
                    if hasattr(chunk, 'text') and chunk.text:
                        print(f"[LLM] Received chunk: {chunk.text[:100]}...")
                        full_response += chunk.text
                        yield chunk.text
                except Exception as chunk_error:
                    print(f"[ERROR] Chunk processing error: {str(chunk_error)}")
                    continue

            if not full_response:
                print("[ERROR] No valid response generated")
                yield "I apologize, but I cannot process this query at the moment. Please try rephrasing your question."

        except Exception as e:
            print(f"[ERROR] Error in generate_response: {str(e)}")
            print(f"[ERROR] Error type: {type(e).__name__}")
            
            if "finish_reason=1" in str(e) or "safety" in str(e).lower():
                yield "I apologize, but I need to keep my responses focused on legal topics. Please ask a law-related question."
            else:
                yield "Error: Something happened. Please try again later."

        finally:
            print("[LLM] Response generation completed")
    def sanitize_query(self, query: str) -> str:
        """Sanitize and correct the query before vector search."""
        try:
            print(f"[LLM] Sanitizing query: {query}")
            
            prompt = f"""
            You are a legal assistant. Your task is to correct and standardize this query.
            Keep the response focused only on legal terminology and concepts.
            
            Rules:
            1. Fix spelling mistakes
            2. Standardize legal terms
            3. Keep numbers unchanged
            4. Return only the corrected query
            5. Just correct the typogrpahical errors
            
            Query: {query}
            """
            
            print("[LLM] Sending sanitization request...")
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.0,
                        top_p=1.0,
                        top_k=1,
                        max_output_tokens=100
                    )
                )
                
                if hasattr(response, 'text') and response.text:
                    sanitized = response.text.strip()
                    print(f"[LLM] Sanitized result: {sanitized}")
                    return sanitized
                else:
                    print("[LLM] No valid response received, using original query")
                    return query
                    
            except Exception as generation_error:
                print(f"[ERROR] Generation error: {str(generation_error)}")
                return query
                
        except Exception as e:
            print(f"[ERROR] Sanitization error: {str(e)}")
            print(f"[ERROR] Error type: {type(e).__name__}")
            return query



















            
    def validate_legal_document(self, text: str) -> bool:
   
        try:
            prompt = f"""
            Analyze if the following text is related to legal documents, contracts, or law.
            Rules for validation:
            1. Must be related to:
               - Legal documents (e.g., affidavits, petitions, court documents)
               - Contracts or agreements
               - Laws, statutes, or regulations
               - Legal proceedings or court cases
               - Government official documents
               - Legal rights and obligations
            2. Should contain legal terminology or references
            3. Must have formal document structure or legal context
            
            Only respond with "YES" if it meets the criteria, "NO" if it doesn't.
            Do not include any other text in your response.
            
            Text to analyze:
            {text[:500]} 
         
            """
            
            response = self.model.generate_content(prompt)
            return response.text.strip().upper() == "YES"
            
        except Exception as e:
            print(f"Error in validate_legal_document: {e}")
            return False
        


    def summarize_text(self, text: str, language: str = "English") -> str:
        """
        Analyze legal text and provide comprehensive, easy-to-understand insights.
        
        Args:
            text (str): The text to analyze
            language (str): The language to use (default: English)
            
        Returns:
            str: JSON string containing structured analysis
            
        Raises:
            ValueError: If the text is not related to legal documents
        """
        try:
            # First validate if it's a legal document
            if not self.validate_legal_document(text):
                raise ValueError("The uploaded document is not a legal document. Please upload only legal documents, contracts, or law-related documents.")

            prompt = f"""
            Analyze the following legal document and provide a comprehensive but easy-to-understand analysis in {language}.
            
            Your response MUST be in valid JSON format with these exact keys,  with all content in {language}:
            {{
                "summary_highlights": "Brief explanation here",
                "key_clauses": ["Point 1", "Point 2", ...],
                "actionable_insights": ["Action 1", "Action 2", ...],
                "potential_risks": ["Risk 1", "Risk 2", ...],
                "recommendations": ["Recommendation 1", "Recommendation 2", ...]
            }}

            Guidelines for each section:
            1. "summary_highlights": A brief, simple explanation of what this document is about and its main purpose
            - Use simple language
            - Avoid complex legal terms where possible
            - Explain as if talking to someone with no legal background

            2. "key_clauses": List the most important parts of the document
            - What are the main points everyone should know?
            - What are the core obligations or rights?
            - What actions are required from each party?

            3. "actionable_insights": What needs to be done?
            - List specific actions required
            - Include deadlines if any
            - Who needs to do what?

            4. "potential_risks": What should people be careful about?
            - Highlight important warnings
            - Point out obligations that could be challenging
            - Mention potential consequences of non-compliance
            - Flag any unusual or strict requirements

            5. "recommendations": Practical advice
            - What steps should be taken now?
            - What should be reviewed carefully?
            - What professional help might be needed?
            - How to protect one's interests?

            Each section should:
            - Use simple, clear language
            - Avoid complex legal jargon (if used, explain in parentheses)
            - Be direct and actionable
            - Focus on practical implications

            Text to analyze:
            {text}

            Remember to provide your response in proper JSON format with the exact structure shown above.
            """
            
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Try to find JSON content if response includes additional text
            try:
                # Look for JSON-like structure
                json_start = response_text.find('{')
                json_end = response_text.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    response_text = response_text[json_start:json_end]
                
                analysis_dict = json.loads(response_text)
                
                # Ensure all required keys are present and in correct format
                required_keys = {
                    "summary_highlights": str,
                    "key_clauses": list,
                    "actionable_insights": list,
                    "potential_risks": list,
                    "recommendations": list
                }
                
                # Convert and validate each section
                for key, expected_type in required_keys.items():
                    if key not in analysis_dict:
                        analysis_dict[key] = [] if expected_type == list else ""
                    elif not isinstance(analysis_dict[key], expected_type):
                        # Convert to proper type if possible
                        if expected_type == list and isinstance(analysis_dict[key], str):
                            analysis_dict[key] = [analysis_dict[key]]
                        elif expected_type == str and isinstance(analysis_dict[key], (list, dict)):
                            analysis_dict[key] = str(analysis_dict[key])
                
                # Ensure lists have at least one item
                for key in ["key_clauses", "actionable_insights", "potential_risks", "recommendations"]:
                    if not analysis_dict[key]:
                        analysis_dict[key] = ["No specific points identified"]
                
                # Add metadata
                analysis_dict["metadata"] = {
                  
                    "language": language,
                    "analyzer_version": "1.0"
                }
                
                return json.dumps(analysis_dict, ensure_ascii=False, indent=2)
                
            except json.JSONDecodeError as je:
                print(f"JSON Decode Error: {je}")
                print(f"Raw response: {response_text}")
             
                # Try to extract useful content even if JSON is malformed
                fallback_dict = {
                    "summary_highlights": "Error parsing response format",
                    "key_clauses": [],
                    "actionable_insights": [],
                    "potential_risks": [],
                    "recommendations": [],
                    "error_details": {
                        "error_type": "json_parse_error",
                        "raw_response": response_text[:500] + "..." if len(response_text) > 500 else response_text
                    },
                    "metadata": {
                        "language": language,
                        "analyzer_version": "1.0",
                        "error": str(je)
                    }
                }
                return json.dumps(fallback_dict, ensure_ascii=False, indent=2)
                
        except ValueError as ve:
            raise ve
        except Exception as e:
            print(f"Error in summarize_text: {e}")
            error_dict = {
                "summary_highlights": "Error analyzing document",
                "key_clauses": [],
                "actionable_insights": [],
                "potential_risks": [],
                "recommendations": [],
                "error_details": {
                    "error_type": "processing_error",
                    "error_message": str(e)
                },
                "metadata": {
                    "language": language,
                    "analyzer_version": "1.0"
                }
            }
            return json.dumps(error_dict, ensure_ascii=False, indent=2)
    def generate_document_response(self, query: str, extracted_text: str, language: str, conversation_history: List[dict]):
        try:
            print("[LLM] Preparing document response...")
            
            # Convert conversation history to string format
            conversation_text = "\n".join([
                f"{msg['role'].title()}: {msg['content']}"
                for msg in conversation_history
            ]) if conversation_history else "No previous conversation"

            full_prompt = f"""
            You are a helpful legal assistant analyzing a document. Use the provided document content to answer questions.
            Your response should be in {language}

            Previous conversation:
            {conversation_text}

            Document Content:
            {extracted_text}

            Current query: {query}

            Instructions for Response:
            1. Focus on the specific document:
            - Use the provided document content as primary source
            - Reference specific parts of the document when relevant
            - If information isn't in the document, say so clearly

            2. Response Structure:
            - Start with a direct answer to the query
            - Quote relevant parts of the document when appropriate
            - Explain complex terms or concepts

            3. Response Format:
            - Use clear, simple language
            - Break down complex information
            - Use bullet points for multiple items
            - Be concise but thorough

            4. Stay focused:
            - Only discuss information related to this specific document
            - Don't make assumptions beyond the provided content
            - If unsure, acknowledge limitations

            FORMATTING RULES:
            - Do not use asterisks (*) for emphasis or bullets
            - Use plain text without markdown formatting
            - Use regular dashes (-) for bullet points
            - Use numbers (1., 2., etc.) for numbered lists
            - Use plain quotes for quotations
            - Do not use any special formatting characters
            Response:
            """

            print("[LLM] Attempting non-streaming response first...")
            try:
                # First try without streaming
                response = self.model.generate_content(
                    full_prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.7,
                        top_p=0.8,
                        top_k=40,
                        max_output_tokens=2048,
                    )
                )
                
                if hasattr(response, 'text') and response.text:
                    print("[LLM] Non-streaming response successful")
                    yield response.text
                    return
                    
            except Exception as non_stream_error:
                print(f"[ERROR] Non-streaming attempt failed: {str(non_stream_error)}")
                # Continue to streaming attempt
            
            print("[LLM] Attempting streaming response...")
            response = self.model.generate_content(
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                    top_p=0.8,
                    top_k=40,
                    max_output_tokens=2048,
                ),
                stream=True
            )

            full_response = ""
            chunk_count = 0
            
            for chunk in response:
                try:
                    if hasattr(chunk, 'text') and chunk.text:
                        chunk_count += 1
                        print(f"[LLM] Processing chunk {chunk_count}")
                        full_response += chunk.text
                        yield chunk.text
                except Exception as chunk_error:
                    print(f"[ERROR] Error processing chunk: {str(chunk_error)}")
                    continue

            if not full_response:
                print("[ERROR] No valid response generated")
                error_message = (
                    "I apologize, but I cannot analyze this document content at the moment. "
                    "This might be because:\n"
                    "1. The content may be outside my scope of legal analysis\n"
                    "2. The document format needs to be adjusted\n"
                    "3. The query needs to be more specific to the legal aspects\n\n"
                    "Please try rephrasing your question or provide different document content."
                )
                yield error_message

        except Exception as e:
            print(f"[ERROR] Error in generate_document_response: {str(e)}")
            print(f"[ERROR] Error type: {type(e).__name__}")
            
            if "finish_reason=1" in str(e) or "safety" in str(e).lower():
                yield (
                    "I apologize, but I cannot process this document content. "
                    "Please ensure the document and query are focused on legal topics and try again."
                )
            else:
                yield "Error: Something happened. Please try again later."

        finally:
            print("[LLM] Document response generation completed")

    def generate_chat_response(self, query: str, conversation_history: List[dict], template_db: List[dict]) -> Generator[str, None, None]:
        """Generate response for legal chat and template generation"""
        try:
            print("[LLM] Preparing chat response...")
            
            # Format conversation history
            conversation_context = "\n".join([
                f"{msg['role'].title()}: {msg['content']}"
                for msg in conversation_history
            ]) if conversation_history else "No previous conversation"

            # Check if query is template-related
            template_keywords = ["create", "generate", "make", "draft", "template", "contract", "agreement", "document"]
            is_template_request = any(keyword in query.lower() for keyword in template_keywords)

            if is_template_request:
                prompt = f"""
                You are a legal document assistant with access to a template database.

                Previous conversation:
                {conversation_context}

                Available templates in database:
                {self._format_template_list(template_db)}

                Current request: {query}

                Instructions:
                1. If user requests a specific type of legal document:
                - Find the most relevant template from the database
                - Customize it according to their needs
                - Include placeholders for required information
                2. If template isn't available:
                - Inform that template isn't in database
                - Suggest similar available templates
                3. Always ensure:
                - Document follows legal requirements
                - Language is clear and professional
                - All necessary clauses are included
                - Formatting is consistent


                FORMATTING RULES:
                - Do not use asterisks (*) for emphasis or bullets
                - Use plain text without markdown formatting
                - Use regular dashes (-) for bullet points
                - Use numbers (1., 2., etc.) for numbered lists
                - Use plain quotes for quotations
                - Do not use any special formatting characters

                Generate appropriate legal document or response:
                """
            else:
                prompt = f"""
                You are a legal assistant having a conversation.

                Previous conversation:
                {conversation_context}

                Current query: {query}

                Instructions:
                1. Only respond to law-related queries
                2. If query is not related to law:
                - Politely explain you can only discuss legal topics
                3. For legal queries:
                - Provide clear, accurate information
                - Use simple language
                - Break down complex concepts
                - Use bullet points when helpful
                - Cite relevant laws/regulations if applicable
                4. If unsure:
                - Acknowledge limitations
                - Suggest consulting a legal professional

                FORMATTING RULES:
                - Do not use asterisks (*) for emphasis
                - Use plain text without markdown formatting
                - Use regular dashes (-) for bullet points
                - Use numbers (1., 2., etc.) for numbered lists
                - Use plain quotes for quotations
                - Do not use any special formatting characters

                Response:
                """

            print("[LLM] Generating response...")
            
            # Try non-streaming first
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.7,
                        top_p=0.8,
                        top_k=40,
                        max_output_tokens=2048,
                    )
                )
                
                if hasattr(response, 'text') and response.text:
                    yield response.text
                    return
                    
            except Exception as non_stream_error:
                print(f"[ERROR] Non-streaming attempt failed: {str(non_stream_error)}")
            
            # Try streaming if non-streaming failed
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                    top_p=0.8,
                    top_k=40,
                    max_output_tokens=2048,
                ),
                stream=True
            )

            full_response = ""
            for chunk in response:
                try:
                    if hasattr(chunk, 'text') and chunk.text:
                        print(f"[LLM] Received chunk: {chunk.text[:100]}...")
                        full_response += chunk.text
                        yield chunk.text
                except Exception as chunk_error:
                    print(f"[ERROR] Chunk processing error: {str(chunk_error)}")
                    continue

            if not full_response:
                yield "I apologize, but I cannot process this query at the moment. Please try rephrasing your question."

        except Exception as e:
            print(f"[ERROR] Error in generate_chat_response: {str(e)}")
            
            if "finish_reason=1" in str(e) or "safety" in str(e).lower():
                yield "I apologize, but I need to keep our conversation focused on legal topics. Please ask a law-related question."
            else:
                yield "Error: Something happened. Please try again later."

        finally:
            print("[LLM] Chat response generation completed")

    def _format_template_list(self, template_db: List[dict]) -> str:
        """Format template database for prompt context"""
        template_info = []
        for template in template_db:
            info = f"- {template.get('title', 'Untitled')}\n"
            info += f"  Type: {template.get('category', 'General')}\n"
            info += f"  Description: {template.get('description', 'No description')}\n"
            template_info.append(info)
        return "\n".join(template_info)
    async def analyze_template(self, template_content: str, mode: str, customization_request: str = None) -> str:
        """Analyze or customize template content"""
        try:
            if mode == 'guide':
                prompt = self._create_guide_prompt(template_content)
                response = self.model.generate_content(prompt)
                return response.text  # Return raw text instead of JSON
            elif mode == 'complete':
                if not customization_request:
                    raise ValueError("Field values are required for template completion")
                prompt = self._create_complete_prompt(template_content, customization_request)
                response = self.model.generate_content(prompt)
                return response.text
            elif mode == 'customize':
                if not customization_request:
                    raise ValueError("Customization request is required for customize mode")
                prompt = self._create_customize_prompt(template_content, customization_request)
                response = self.model.generate_content(prompt)
                return response.text
            else:
                raise ValueError("Invalid mode. Must be 'guide', 'complete', or 'customize'")
        except Exception as e:
            print(f"Template analysis error: {str(e)}")
            raise

    # def _create_guide_prompt(self, template_content: str) -> str:
    #     return f"""
    #     Analyze this template and identify all fields that need to be filled:
        
    #     Template Content:
    #     {template_content}
        
    #     Please provide a clear response in this format:
    #     Make sure sure that each fields have clear indication
    #     "The required fields are: [list fields here]. You can provide your answers as: [instructions on how to provide answers]"
        
    #     Make the response clear and easy to understand.
    #     Do not use JSON format.
    #     Keep it in a single paragraph.
    #     """
    def _create_guide_prompt(self, template_content: str) -> str:
        return f"""
        You are a legal document expert. Analyze this template and identify ALL fields that need to be filled:
        
        Template Content:
        {template_content}
        
        INSTRUCTIONS:
        1. Identify EVERY field in the template that requires user input, even if the field already has a value
        2. Include fields even if they already have placeholder/default values, but leave fields that are for signatures
            
        3. Group related fields into a single field if they are logically connected
        - For example, if a date is split into day, month, and year fields, combine them into one field like "Affidavit Swearing Date (Day/ Month/ Year)"
        - Similarly, group fields like "Location of Affidavit Execution" into one field if they are logically connected
        4. For fields that may require multiple entries (e.g., deliverables), specify that clearly
        - Use a format like "Deliverables (List all items or services to be delivered. Each item should be described clearly and concisely)"
        5. For fields with predefined choices (e.g., Marital Status), list all available options
       - Use a format like "Marital Status (Choose one: Married/ Single/ Divorced/ Widowed)"
        6. For each field, provide a clear explanation of:
        - What information is expected
        - Why this information is needed
        - Use commas to separate the fields (Field1(explanation), Field2(explanation, etc.))
        - Avoid using any commas in the explanation of the fields
        

        For example:
        - For a date field: "Effective Date (date when the contract is effective)"
        - For a name field: "Party Name (Name of someone in the clause)"
        - For a list field: "Deliverables (List all items or services to be delivered. Each item should be described clearly and concisely)"

        Format your response like this:
        "The required fields are: Field1 (short and concise explanation of what this field is for), Field2 (short and concise explanation of what this field is for), etc."
        
        Make the response clear and comprehensive.
        Do not use JSON format.
        List all fields in a single paragraph with clear explanations in parentheses.
        """

    def _create_complete_prompt(self, template_content: str, field_values: str) -> str:
        return f"""
        Complete this template with the provided field values:

        Template Content:
        {template_content}

        Provided Field Values:
        {field_values}

        STRICT INSTRUCTIONS:
        1. MUST precisely implement ALL changes requested by the user
        2. If a requested change would make the document legally invalid:
        - Make the closest legally valid modification
        - Add [LEGAL_NOTE: explanation] after that section
        3. Maintain exact formatting and structure of original template
        4. Keep all legal clauses and protections intact unless specifically requested to change
        5. Preserve:
        - Paragraph spacing
        - Numbering format
        - Section headers
        - Legal terminology
        6. Only modify elements specifically mentioned in the request
        7. Do not add explanations or comments outside [LEGAL_NOTE]
        8. Return ONLY the modified template content

        VERIFICATION CHECKLIST:
        - Have ALL requested changes been implemented?
        - Is the document still legally valid?
        - Does it maintain original formatting?
        - Are all sections properly numbered?
        - Is legal terminology correct?

        FORMAT YOUR RESPONSE AS THE TEMPLATE TEXT ONLY.
        DO NOT include any explanations, JSON, or other content.
        """
    def _create_customize_prompt(self, template_content: str, customization_request: str) -> str:
        return f"""
        Customize this template according to the following request:
        
        Template:
        {template_content}
        
        Customization Request:
        {customization_request}
        
        STRICT INSTRUCTIONS:
        1. IMMEDIATELY implement ALL requested changes
        2. DO NOT ask questions - make reasonable assumptions based on the request
        3. If a change would be legally risky:
        - Implement the safest valid alternative
        - Add [LEGAL_NOTE: brief explanation] after that section
        4. MUST preserve:
        - Document structure
        - Section numbering
        - Legal validity
        - Professional formatting
        5. For any unclear details:
        - Use standard legal defaults
        - Use placeholder text in format: [PLACEHOLDER: description]
        
        ABSOLUTE REQUIREMENTS:
        - Return ONLY the modified template
        - No questions or explanations outside [LEGAL_NOTE]
        - No JSON formatting
        - No additional commentary
        - No asking for clarification
        - Direct implementation of all requests

        FORMATTING RULES:
                - Do not use asterisks (*) for emphasis
                - Use plain text without markdown formatting
                - Use regular dashes (-) for bullet points
                - Use numbers (1., 2., etc.) for numbered lists
                - Use plain quotes for quotations
                - Do not use any special formatting characters


        RESPONSE FORMAT:
        Return only the modified template with any necessary [LEGAL_NOTE] or [PLACEHOLDER] markers.
        Do not include any other text, questions, or explanations.
        """
