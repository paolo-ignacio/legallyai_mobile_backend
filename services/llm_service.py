import json
from typing import List, Dict, Generator
# import google.generativeai as genai
from config import Settings
from .conversation_manager import ConversationManager
from google.cloud import aiplatform
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, FinishReason, SafetySetting
settings = Settings()
import os
class LLMService:
    def __init__(self):
        try:
            print("[LLM] Initializing LLM Service...")
            # if not settings.GEMINI_API_KEY:
            #     raise ValueError("GEMINI_API_KEY is not set")
                
            # genai.configure(api_key=settings.GEMINI_API_KEY)
            
            # # Initialize model with default configuration
            # self.model = genai.GenerativeModel(
            #     # "gemma-3-27b-it",
            #     "gemini-2.0-flash-lite",
            #     generation_config=genai.types.GenerationConfig(
            #         temperature=0.7,
            #         top_p=0.8,
            #         top_k=40,
            #         max_output_tokens=2048,
            #     )
            # )
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "legallyai-8f1cc-firebase-adminsdk-fbsvc-0dab35fb52.json"
            
            # 2. Initialize Vertex AI
            # Project ID is usually in your JSON file (legallyai-8f1cc)
            vertexai.init(project="legallyai-8f1cc", location="us-central1")
            
            # 3. Initialize Model
            # Use Vertex AI model names (e.g., "gemini-1.5-flash-001")
            self.model = GenerativeModel(
                "gemini-2.0-flash-001",
                generation_config=GenerationConfig(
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

    def _handle_llm_exceptions(self, e: Exception):
        """Centralized handler for critical LLM exceptions."""
        error_str = str(e).lower()
        # Check for authentication, grant, JWT, or severe timeout errors
        if 'invalid_grant' in error_str or 'jwt' in error_str or '503' in error_str or 'timeout' in error_str:
            print(f"[FATAL_LLM_ERROR] Critical authentication or connection error: {e}")
            # Raise a specific error to be caught by the API endpoints
            raise PermissionError(f"LLM service authentication or connection failed: {e}")
    def generate_response(self, query: str, search_results: List[dict], conversation_history: List[dict]):

        web_sources = [r for r in search_results if r.get("source_type") == "web"]
        rag_sources = [r for r in search_results if r.get("source_type") != "web"]
        
        source_info = ""
        if rag_sources:
            source_info += "Information from our legal database:\n" + self._format_sources(rag_sources)
        if web_sources:
            source_info += "\nSupplemental information from the web:\n" + self._format_sources(web_sources)
            source_info += "\nNote: Web sources may not be as reliable as our verified legal database."
        
        try:
            print("[LLM] Preparing context and prompt...")
            context_text = "\n\n".join([
                f"{result['act_type']} No. {result['act_number']} ({result['approval_date']})\n"
                f"Content: {result['content']}"
                for result in search_results
            ])

         
            # print("[LLM] Generating response...")
            conversation_context = "\n".join([
                f"{msg['role'].title()}: {msg['content']}"
                for msg in conversation_history
            ])

            full_prompt = f"""
            Previous conversation:
            {conversation_context}
            
            Context from knowledge base: 
            {self._format_sources(search_results) if search_results else "No context available."}

            User's effective query (with context): {query}

            Instructions for Response:
            You are a legal assistant providing information about Philippine laws.
            Your primary goal is to answer the "User's effective query" using the "Context from knowledge base" and "Previous conversation".

            1. If the "User's effective query" is about a specific law:
            - Use information from the provided context.
            - If the law isn't in the context, state that you don't have information on it.

            2. If the "User's effective query" is about a legal concept, definition, or comparison (e.g., resolution vs contract):
            - Provide a clear, factual explanation even if the context does not contain it.
            - When context is missing or insufficient, use your general legal knowledge to answer.
            - Keep the explanation neutral, concise, and oriented to the Philippine setting when applicable.

            3. If the "User's effective query" is a scenario asking for advice:
            - Provide advice based on Philippine laws from the context.
            - Always include a disclaimer to consult a real lawyer.

            4. If giving a response, do not include the source. 
            Example:
            - Data privacy act is about ..... (Source 1).
            - Do not include the "(Source 1)" or anything like that

            5. **Off-Topic and Invalid Query Check (CRITICAL - READ CAREFULLY):**

            **A. INVALID/NONSENSICAL QUERIES - Respond with rejection message:**
            If the "User's effective query" matches ANY of these patterns, respond ONLY with:
            "Sorry, I can only assist with law-related queries such as explaining legal terms, legal advice, or the provisions of certain laws in the Philippines."

            Invalid query patterns:
            - Single characters: "?", "*", "!", "@", "#", etc.
            - Incomplete phrases: "what is", "ano to", "how to", "tell me", "can you"
            - Random/garbled text: "asdfgh", "qweqwe", "hjkl", "wqeqwe", etc.
            - Nonsense combinations: "?qwe", "!@#", "123abc", etc.
            - Just punctuation: "...", "???", "!!!", "---", etc.
            - Just numbers: "123", "456789", etc.
            - Repeated characters: "aaaa", "????", "----", etc.
            - Empty or whitespace-only queries

            **B. OFF-TOPIC QUERIES - Respond with rejection message:**
            If the query is complete but NOT related to law/legal topics:
            - Weather: "what is the weather", "will it rain"
            - Non-law abbreviation: "what is bsit", "what is bschem"
            - Entertainment: "tell me a joke", "sing a song"
            - General knowledge: "who is the president", "what is 2+2"
            - Personal questions: "how are you", "what's your name"
            - Non-legal requests: "write me a story", "translate this"

            **C. FOLLOW-UP QUESTIONS - ALLOW THESE:**
            - If the query seems vague BUT there is "Previous conversation" with legal context, ALLOW it
            - Examples that should be ALLOWED:
            * "what about penalties" (after discussing a law)
            * "how much" (after discussing fees/fines)
            * "can they do that" (after discussing legal scenarios)
            * "is that legal" (after discussing actions)
            - Trust that contextual queries from create_contextual_query already have proper context

            **D. DECISION LOGIC:**
            1. First check: Is query complete and meaningful? 
            - If NO → Reject (pattern A or B)
            2. Second check: Is there previous legal conversation?
            - If YES → Allow the query (even if vague)
            - If NO → Check if query is law-related
            3. Third check: Is query about law/legal topics?
            - If YES → Answer it
            - If NO → Reject

            **REJECTION MESSAGE:**
            "Sorry, I can only assist with law-related queries such as explaining legal terms, legal advice, or the provisions of certain laws in the Philippines."

            **DO NOT:**
            - DO NOT reject valid follow-up questions when there's conversation history
            - DO NOT reject queries that mention legal terms (even if poorly phrased)
            - DO NOT reject queries about contracts, laws, rights, obligations, legal processes
            - DO NOT overthink - if in doubt and there's conversation history, ALLOW it

            FORMATTING RULES:
            - Use plain text without markdown.
            - Use dashes (-) for bullet points.
            - Use numbers (1., 2., etc.) for lists.

            Response:
            """

            print("[LLM] Generating response...")
            
            # First try without streaming
            try:
                response = self.model.generate_content(
                    full_prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
                        temperature=0.7,
                        top_p=0.8,
                        top_k=40,
                        max_output_tokens=2048,
                    )
                )
                
                if hasattr(response, 'text') and response.text:
                    yield response.text
                    return
                # response = self.model.generate_content(
                #     full_prompt,
                #     generation_config=genai.types.GenerationConfig(
                #         temperature=0.7,
                #         top_p=0.8,
                #         top_k=40,
                #         max_output_tokens=2048,
                #     )
                # )
                
                # if hasattr(response, 'text') and response.text:
                #     yield response.text
                #     return
                
            except Exception as non_stream_error:
                print(f"[ERROR] Non-streaming attempt failed: {str(non_stream_error)}")
                # Continue to streaming attempt if non-streaming fails
            
            # Try with streaming if non-streaming failed
            print("[LLM] Attempting with streaming...")
            # response = self.model.generate_content(
            #     full_prompt,
            #     generation_config=genai.types.GenerationConfig(
            #         temperature=0.7,
            #         top_p=0.8,
            #         top_k=40,
            #         max_output_tokens=2048,
            #     ),
            #     stream=True
            # )
            response = self.model.generate_content(
                full_prompt,
                generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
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
        except Exception as e:
            self._handle_llm_exceptions(e)

            print(f"[ERROR] Error in generate_response: {str(e)}")
            print(f"[ERROR] Error type: {type(e).__name__}")
        finally:
            print("[LLM] Response generation completed")
   
    def sanitize_query(self, query: str) -> str:
        """Sanitize and correct the query before vector search."""
        try:
            print(f"[LLM] Sanitizing query: {query}")
            
            prompt = f"""
            You are a query correction assistant. Your task is to correct spelling mistakes and standardize the query.

            **CRITICAL VALIDATION RULES - CHECK THESE FIRST:**
            
            **A. INVALID/NONSENSICAL QUERIES - Return query as-is (will be filtered later):**
            If the query matches ANY of these patterns, DO NOT attempt to correct it. Return it exactly as provided:
            - Single characters: "?", "*", "!", "@", "#", etc.
            - Incomplete phrases: "what is", "ano to", "how to", "tell me", "can you" (without any context)
            - Random/garbled text: "asdfgh", "qweqwe", "hjkl", "wqeqwe", etc.
            - Nonsense combinations: "?qwe", "!@#", "123abc", etc.
            - Just punctuation: "...", "???", "!!!", "---", etc.
            - Just numbers: "123", "456789", etc.
            - Repeated characters: "aaaa", "????", "----", etc.
            - Empty or whitespace-only queries
            
            **B. OFF-TOPIC QUERIES - Return query as-is:**
            If the query is complete but clearly NOT related to law/legal topics, return as-is:
            - Weather: "what is the weather", "will it rain"
            - Entertainment: "tell me a joke", "sing a song"
            - General knowledge: "who is the president", "what is 2+2"
            - Personal questions: "how are you", "what's your name"
            - Non-legal requests: "write me a story", "translate this"

            **C. VALID QUERIES TO CORRECT:**
            Only correct queries that:
            - Are complete sentences or phrases
            - Contain legal terms, law references, or legal concepts
            - Have spelling/grammar errors but clear legal intent
            
            **CORRECTION RULES (ONLY for valid legal queries):**
            1. Fix spelling mistakes ONLY
            2. Fix basic grammar errors
            3. Keep numbers, abbreviations (like RA, DOLE), and legal terms unchanged
            4. Preserve the original meaning and intent
            5. Return ONLY the corrected query text

            **DO NOT:**
            - DO NOT add "Query:" or "Corrected query:" prefix
            - DO NOT add any explanation or commentary
            - DO NOT wrap in quotes unless the original query had quotes
            - DO NOT change legal terminology or abbreviations
            - DO NOT attempt to "fix" queries that are invalid/off-topic

            **EXAMPLES:**

            Invalid query (return as-is):
            Input: "?"
            Output: ?

            Invalid query (return as-is):
            Input: "qweqwe"
            Output: qweqwe

            Off-topic query (return as-is):
            Input: "tell me a joke"
            Output: tell me a joke

            Valid query with typo (correct it):
            Input: "what is RA 11058"
            Output: what is RA 11058

            Valid query with typo (correct it):
            Input: "can a company fire a employe 4 insubordination"
            Output: can a company fire an employee for insubordination

            Valid query with typo (correct it):
            Input: "telll me about kontrata"
            Output: tell me about kontrata

            **NOW PROCESS THIS QUERY:**
            Query: {query}

            **YOUR RESPONSE (corrected query or original if invalid/off-topic):**
            """
            
            print("[LLM] Sending sanitization request...")
            try:
                # response = self.model.generate_content(
                #     prompt,
                #     generation_config=genai.types.GenerationConfig(
                #         temperature=0.0,
                #         top_p=1.0,
                #         top_k=1,
                #         max_output_tokens=100
                #     )
                # )
                response = self.model.generate_content(
                    prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
                        temperature=0.0,
                        top_p=1.0,
                        top_k=40,
                        max_output_tokens=2048,
                    )
                )
                
                # Check for valid response with proper finish reason
                if hasattr(response, 'candidates') and response.candidates:
                    candidate = response.candidates[0]
                    finish_reason = getattr(candidate, 'finish_reason', None)
                    
                    if finish_reason == 2: # SAFETY
                        print(f"[LLM_WARN] Sanitization blocked by safety filter. Falling back to original query.")
                        return query
                    elif finish_reason not in [1, 3]:  # Not STOP or MAX_TOKENS
                        print(f"[LLM_WARN] Sanitization had unexpected finish_reason: {finish_reason}. Falling back.")
                        return query

                if hasattr(response, 'text') and response.text:
                    sanitized = response.text.strip()
                    print(f"[LLM] Sanitized result: {sanitized}")
                    return sanitized
                else:
                    print("[LLM_WARN] No valid text in sanitization response, using original query")
                    return query
                    
            except Exception as generation_error:
                print(f"[ERROR] Generation error during sanitization: {str(generation_error)}")
                return query
                
        except Exception as e:
            # Add the centralized exception handler here
            self._handle_llm_exceptions(e)
            print(f"[ERROR] Top-level sanitization error: {str(e)}")
            return query    
    def create_contextual_query(self, query: str, conversation_history: List[dict]) -> str:
        """Create a self-contained search query based on conversation history."""
        if not conversation_history:
            return query

        try:
            print(f"[LLM] Creating contextual query for: {query}")
            
            # Format the last few turns of the conversation
            history_context = "\n".join([
                f"{msg['role'].title()}: {msg['content']}"
                for msg in conversation_history[-4:] # Use last 4 messages for context
            ])

            prompt = f"""
            You are a search query generator. Convert the current query into a complete, standalone search query using conversation context.

            **CRITICAL VALIDATION RULES - CHECK THESE FIRST:**

            **A. INVALID/NONSENSICAL QUERIES - Return as-is:**
            If the current query matches ANY of these patterns AND has NO relevant conversation history, return the query exactly as provided:
            - Single characters: "?", "*", "!", "@", "#", etc.
            - Incomplete phrases WITHOUT context: "what is", "ano to", "how to", "tell me"
            - Random/garbled text: "asdfgh", "qweqwe", "hjkl", "wqeqwe", etc.
            - Nonsense combinations: "?qwe", "!@#", "123abc", etc.
            - Just punctuation: "...", "???", "!!!", "---", etc.
            - Repeated meaningless characters: "aaaa", "????", "----", etc.

            **B. OFF-TOPIC QUERIES - Return as-is:**
            If the query is NOT connected to the legal conversation history, return as-is:
            - Weather queries with no legal context
            - Entertainment requests unrelated to conversation
            - Personal questions not following legal discussion

            **C. VALID FOLLOW-UP QUERIES - CREATE CONTEXTUAL QUERY:**
            If the query seems vague BUT the conversation history contains legal context, CREATE a detailed search query:
            - "what about penalties" (after discussing a law) → "penalties under [law name]"
            - "how much" (after discussing fees) → "fee amounts for [legal process]"
            - "is that legal" (after discussing action) → "legality of [specific action]"

            **RULES FOR CREATING CONTEXTUAL QUERIES:**
            1. Return ONLY a single, standalone search query
            2. Maximum of under 400 characters
            3. Incorporate relevant details from conversation
            4. If current query is already complete and self-contained, return it unchanged
            5. DO NOT add prefixes like "Search query:" or "Generated query:"
            6. DO NOT add explanations or commentary
            7. DO NOT wrap in quotes unless necessary

            **EXAMPLES:**

            Example 1 - Valid follow-up (CREATE contextual query):
            Previous conversation:
            User: Tell me about RA 11058
            Assistant: RA 11058 is the Occupational Safety and Health Law...
            Current query: what about penalties
            **YOUR OUTPUT:** penalties under RA 11058

            Example 2 - Already complete (RETURN as-is):
            Previous conversation:
            User: What is a lease contract?
            Current query: What is a deed of sale?
            **YOUR OUTPUT:** What is a deed of sale?

            Example 3 - Invalid with legal context (CREATE contextual query):
            Previous conversation:
            User: Can I terminate an employee?
            Assistant: Yes, under certain conditions...
            Current query: ?
            **YOUR OUTPUT:** conditions for terminating an employee in the Philippines

            Example 4 - Invalid WITHOUT legal context (RETURN as-is):
            Previous conversation:
            [None or unrelated]
            Current query: ?
            **YOUR OUTPUT:** ?

            Example 5 - Garbled WITHOUT legal context (RETURN as-is):
            Previous conversation:
            [None]
            Current query: qweqwe
            **YOUR OUTPUT:** qweqwe

            Example 6 - Off-topic (RETURN as-is):
            Previous conversation:
            User: What is RA 11058?
            Current query: tell me a joke
            **YOUR OUTPUT:** tell me a joke

            **NOW GENERATE THE SEARCH QUERY:**

            Previous conversation:
            {history_context}

            Current query: {query}

            **YOUR OUTPUT (search query only, no prefix):**
            """


            # response = self.model.generate_content(
            #     prompt,
            #     generation_config=genai.types.GenerationConfig(
            #         temperature=0.0,
            #         max_output_tokens=100
            #     )
            # )
            response = self.model.generate_content(
                    prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
                        temperature=0.0,
                        # top_p=0.8,
                        # top_k=40,
                        max_output_tokens=2048,
                    )
                )

            # Check if response was blocked by safety filters
            if hasattr(response, 'prompt_feedback') and response.prompt_feedback:
                block_reason = getattr(response.prompt_feedback, 'block_reason', None)
                if block_reason:
                    print(f"[LLM] Contextual query blocked by safety filter: {block_reason}")
                    print(f"[LLM] Falling back to original query")
                    return query

            # Check for valid response with proper finish reason
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                finish_reason = getattr(candidate, 'finish_reason', None)
                
                # finish_reason: 1 = STOP (normal completion)
                # finish_reason: 2 = SAFETY (blocked)
                # finish_reason: 3 = MAX_TOKENS
                if finish_reason == 2:
                    print(f"[LLM] Response blocked by safety filter (finish_reason: 2)")
                    print(f"[LLM] Falling back to original query")
                    return query
                elif finish_reason not in [1, 3]:  # Not STOP or MAX_TOKENS
                    print(f"[LLM] Unexpected finish_reason: {finish_reason}")
                    print(f"[LLM] Falling back to original query")
                    return query

            # Extract text if available
            if hasattr(response, 'text') and response.text:
                contextual_query = response.text.strip()
                print(f"[LLM] Contextual query generated: {contextual_query}")
                return contextual_query
            
            print(f"[LLM] No valid text in response, falling back to original query")
            return query

        except Exception as e:
            self._handle_llm_exceptions(e)
            print(f"[ERROR] Failed to create contextual query: {e}. Falling back to original query.")
            return query
    # def create_contextual_query(self, query: str, conversation_history: List[dict]) -> str:
    #     """Create a self-contained search query based on conversation history."""
    #     if not conversation_history:
    #         return query

    #     try:
    #         print(f"[LLM] Creating contextual query for: {query}")
            
    #         # Format the last few turns of the conversation
    #         history_context = "\n".join([
    #             f"{msg['role'].title()}: {msg['content']}"
    #             for msg in conversation_history[-4:] # Use last 4 messages for context
    #         ])

    #         prompt = f"""
    #         Based on the following conversation history, convert the "Current query" into a self-contained, detailed search query that can be understood without the history.

    #         **Rules:**
    #         1. The new query MUST be a single, concise question or phrase.
    #         2. It MUST incorporate necessary context from the "Previous conversation".
    #         3. It MUST be under 400 characters.
    #         4. If the current query is already self-contained, return it as is.

    #         **Example 1:**
    #         Previous conversation:
    #         User: Tell me about the penalties in RA 11058.
    #         Assistant: RA 11058, or the OSH Law, outlines several penalties...
    #         Current query: what about for employers?
    #         **Generated Search Query:** Penalties for employers under RA 11058

    #         **Example 2:**
    #         Previous conversation:
    #         User: What is a contract of lease?
    #         Current query: What is a deed of sale?
    #         **Generated Search Query:** What is a deed of sale?

    #         **Conversation to Analyze:**
    #         Previous conversation:
    #         {history_context}

    #         Current query: {query}

    #         **Generated Search Query:**
    #         """

    #         response = self.model.generate_content(
    #             prompt,
    #             generation_config=genai.types.GenerationConfig(
    #                 temperature=0.0,
    #                 max_output_tokens=100
    #             )
    #         )

    #         if hasattr(response, 'text') and response.text:
    #             contextual_query = response.text.strip()
    #             print(f"[LLM] Contextual query generated: {contextual_query}")
    #             return contextual_query
            
    #         return query # Fallback to original query

    #     except Exception as e:
    #         self._handle_llm_exceptions(e)
    #         print(f"[ERROR] Failed to create contextual query: {e}. Falling back to original query.")
    #         return query
    def _format_sources(self, sources: List[dict]) -> str:
        """Format a list of sources (from RAG or web) into a readable string."""
        if not sources:
            return "No sources available."
            
        formatted_sources = []
        for idx, source in enumerate(sources, 1):
            # Create a header with source number and title
            header = f"Source {idx}: {source.get('title', 'Untitled')}"
            
            # For RAG sources, include law/act information if available
            if source.get("act_type") and source.get("act_number"):
                header += f" - {source.get('act_type')} No. {source.get('act_number')}"
                if source.get("approval_date"):
                    header += f" ({source.get('approval_date')})"
            
            # For web sources, include the URL
            if source.get("source_type") == "web" and source.get("url"):
                header += f"\nURL: {source.get('url')}"
            
            # Add the content
            content = source.get("content", "No content available")
            # Truncate very long content
            if len(content) > 1000:
                content = content[:997] + "..."
                
            # Combine header and content
            formatted_source = f"{header}\n{content}\n"
            formatted_sources.append(formatted_source)
            
        return "\n".join(formatted_sources)
    
    def validate_legal_document(self, text: str) -> bool: 
        try:
            prompt = f"""
            Analyze if the following text is related to legal documents, contracts, or law.
            Rules for validation:
            
            1. Document Category - Must be related to:
            - Legal documents (e.g., affidavits, petitions, court documents)
            - Contracts or agreements
            - Laws, statutes, or regulations
            - Legal proceedings or court cases
            - Government official documents
            - Legal rights and obligations
            
            2. Legal Terminology & References:
            - Should contain legal terms and phrases
            - May include citations to laws, cases, or statutes
            - May contain legal definitions sections
            - Presence of technical legal language
            
            3. Document Structure:
            - Must have formal document structure or legal context
            - May contain numbered paragraphs/sections
            - May have hierarchical organization (Articles, Sections, Subsections)
            - May include formal headings and subheadings
            - May follow standardized legal formatting
            
            4. Authentication Elements - Look for:
            - Signatures, notarizations, seals
            - Official letterheads or watermarks
            - Certification statements
            - Attestation clauses
            
            5. Jurisdictional Indicators:
            - References to specific courts or jurisdictions
            - Citations to applicable laws, codes, or regulations
            - Venue statements
            - Governing law provisions
            
            6. Identification Elements:
            - Case numbers, docket numbers
            - Filing dates and reference numbers
            - Document ID systems
            - Matter references
            
            7. Execution Components:
            - Witness blocks
            - Dated signature lines
            - Acknowledgment sections
            - Execution date clauses
            
            8. Legal Effect Language:
            - Enforceability clauses
            - Remedy/penalty sections
            - Rights and obligations clearly defined
            - Legal consequences stated
            
            9. Text Quality Requirements:
            - Must NOT contain mostly unintelligible or garbled text
            - Document must be generally readable and coherent
            - Random character sequences or predominantly nonsensical content disqualifies the document
            
            Only respond with "YES" if it meets sufficient criteria to be classified as a legal document, "NO" if it doesn't.
            Do not include any other text in your response.
            
            Text to analyze:
            {text} 
            """
            
            response = self.model.generate_content(prompt)
            is_legal = response.text.strip().upper() == "YES"
            
            if not is_legal:
                # This is the critical change. Instead of just returning False,
                # we raise an error that will be caught by the calling function.
                print("[WARN] No legal document markers found in extracted text. Raising validation error.")
                raise ValueError("The uploaded document does not appear to be a legal document. Please upload a valid contract, law, or other legal text.")
            
            return is_legal
    
            
        except Exception as e:
            # Add the centralized exception handler here
            self._handle_llm_exceptions(e)

            # If the error is already a ValueError, re-raise it. Otherwise, wrap it.
            if isinstance(e, ValueError):
                raise e
            print(f"Error in validate_legal_document: {e}")
            return False
    
    def _get_related_philippine_laws(self, text: str, document_type: str) -> List[str]:
        """Find Philippine laws related to the document content."""
        try:
            # Extract key legal concepts
            legal_concepts_prompt = f"""
            Extract 3-5 key legal concepts or topics from this {document_type}.
            Focus on elements that would be governed by Philippine laws.
            
            Document excerpt:
            {text[:3000]}
            
            Return ONLY a comma-separated list of key legal concepts (e.g., "property ownership, inheritance, land rights").
            """
            
            # concepts_response = self.model.generate_content(
            #     legal_concepts_prompt,
            #     generation_config=genai.types.GenerationConfig(
            #         temperature=0.2,
            #         top_p=0.95,
            #         top_k=40,
            #         max_output_tokens=100
            #     )
            # )
            concepts_response = self.model.generate_content(
                    legal_concepts_prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
                        temperature=0.7,
                        top_p=0.8,
                        top_k=40,
                        max_output_tokens=2048,
                    )
                )
            
            legal_concepts = concepts_response.text.strip() if hasattr(concepts_response, 'text') else ""
            
            # Format web search query
            search_query = f"Philippine laws related to {document_type} {legal_concepts}"
            
            # Use the SearchService to perform web search
            from .search_service import SearchService
            search_service = SearchService()
            web_results = search_service.web_search(search_query)
            
            # Extract relevant law names using LLM
            laws_prompt = f"""
            Extract names of specific Philippine laws, acts, or legal codes relevant to a {document_type} involving {legal_concepts}.
            
            Search results:
            {web_results[:5] if web_results else 'No search results available'}
            
            Return a list of ONLY the most relevant Philippine laws, codes, or acts by name.
            Format: ["Law 1", "Law 2", "Law 3"]
            Maximum 5 laws.
            """
            
            laws_response = self.model.generate_content(laws_prompt)
            
            # Parse the response to extract law names
            if hasattr(laws_response, 'text'):
                laws_text = laws_response.text.strip()
                # Extract content within brackets
                import re
                match = re.search(r'\[(.*?)\]', laws_text)
                if match:
                    laws = [law.strip().strip('"\'') for law in match.group(1).split(',')]
                    return [law for law in laws if law]  # Filter out empty items
            
            return []
            
        except Exception as e:
            # Add the centralized exception handler here
            self._handle_llm_exceptions(e)

            print(f"Error finding related laws: {e}")
            return []


    def summarize_text(self, text: str, language: str = "English", include_related_laws: bool = True) -> str:
        """
        Analyze legal text and provide comprehensive, easy-to-understand insights.
        
        Args:
            text (str): The text to analyze
            language (str): The language to use (default: English)
            include_related_laws (bool): Whether to include related Philippine laws
            
        Returns:
            str: JSON string containing structured analysis
        """
        try:
            # First validate if it's a legal document
            if not self.validate_legal_document(text):
                raise ValueError("The uploaded document is not a legal document. Please upload only legal documents, contracts, or law-related documents.")

            # First pass - document type classification and initial analysis
            classification_prompt = f"""
            Analyze this legal document and provide a single phrase classifying its type.
            Document types include: Contract, Agreement, Law, Statute, Affidavit, Deed, Court Order, Petition, Complaint, etc.
            Be specific (e.g., "Employment Contract", "Lease Agreement", "Property Deed").
            
            Document content:
            {text[:2000]}
            
            Respond with ONLY the document type as a single phrase.
            """
            
            # document_type_response = self.model.generate_content(
            #     classification_prompt,
            #     generation_config=genai.types.GenerationConfig(
            #         temperature=0.1,
            #         top_p=0.95,
            #         top_k=40,
            #         max_output_tokens=50
            #     )
            # )
            document_type_response = self.model.generate_content(
                    classification_prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
                        temperature=0.1,
                        top_p=0.95,
                        top_k=40,
                        max_output_tokens=2048,
                    )
                )
            document_type = document_type_response.text.strip() if hasattr(document_type_response, 'text') else "Legal Document"
            
            # Get relevant Philippine laws if requested
            related_laws = []
            if include_related_laws:
                related_laws = self._get_related_philippine_laws(text, document_type)
                
            # Full document analysis prompt
            prompt = f"""
            Analyze the following {document_type} and provide a comprehensive but easy-to-understand analysis in {language}.
            
            Your response MUST be in valid JSON format with these exact keys, with all content in {language}:
            {{
                "summary_highlights": "Brief explanation here including classification as {document_type} and mentions of related Philippine laws",
                "key_clauses": ["Point 1", "Point 2", ...],
                "actionable_insights": ["Action 1", "Action 2", ...],
                "potential_risks": ["Risk 1", "Risk 2", ...],
                "recommendations": ["Recommendation 1", "Recommendation 2", ...]
            }}

            Guidelines for each section:
            1. "summary_highlights": A brief explanation of this document's purpose and type
            - Clearly state this is a {document_type}
            - Mention these related Philippine laws if relevant: {", ".join(related_laws) if related_laws else "none identified"}
            - Use simple language avoiding complex legal terms

            2. "key_clauses": List the most important parts of the document
            - Focus on core obligations, rights, requirements

            3. "actionable_insights": What actions are required based on this document
            - Include deadlines, requirements, and responsibilities

            4. "potential_risks": Important legal considerations and warnings
            - Include consequences of non-compliance with this {document_type}
            - Highlight unusual or strict requirements

            5. "recommendations": Practical advice specific to this {document_type} type
            - First recommendation should explain what type of document this is and its standard legal usage
            - Include advice on proper handling of this specific type of document
            - Mention professional help needed for this document type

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
            # Add the centralized exception handler here
            self._handle_llm_exceptions(e)

            print(f"Error in summarize_text: {e}")
            raise RuntimeError(f"Failed to summarize document due to an internal error: {e}")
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
                # response = self.model.generate_content(
                #     full_prompt,
                #     generation_config=genai.types.GenerationConfig(
                #         temperature=0.7,
                #         top_p=0.8,
                #         top_k=40,
                #         max_output_tokens=2048,
                #     )
                # )
                response = self.model.generate_content(
                    full_prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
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
            # response = self.model.generate_content(
            #     full_prompt,
            #     generation_config=genai.types.GenerationConfig(
            #         temperature=0.7,
            #         top_p=0.8,
            #         top_k=40,
            #         max_output_tokens=2048,
            #     ),
            #     stream=True
            # )
            response = self.model.generate_content(
                    full_prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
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
            # Add the centralized exception handler here
            self._handle_llm_exceptions(e)

            print(f"[ERROR] Error in generate_document_response: {str(e)}")
            print(f"[ERROR] Error type: {type(e).__name__}")
            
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

            try:

                response = self.model.generate_content(
                    prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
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
            

            response = self.model.generate_content(
                    prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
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
            # Add the centralized exception handler here
            self._handle_llm_exceptions(e)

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
            # Add the centralized exception handler here
            self._handle_llm_exceptions(e)

            print(f"Template analysis error: {str(e)}")
            raise

    def _create_guide_prompt(self, template_content: str) -> str:
                return f"""
        You are a legal document expert. Analyze this template and identify ALL fields that need to be filled:
        
        Template Content:
        {template_content}
        
        INSTRUCTIONS:
        1. Identify EVERY field in the template that requires user input.
        2. Include fields even if they already have values, showing current values in square brackets.
        3. Skip signature fields unless they contain pre-filled names.

        ABSOLUTE FIELD FORMAT RULES (CRITICAL - FOLLOW EXACTLY):
        - Every field MUST follow this exact structure:
          Field Name (explanation)[text]
        - Parentheses () are ONLY for explanations; NEVER inside the field name.
        - Square brackets [] MUST ONLY contain "Current: value" or "Empty"/"DROPDOWN: ..." or "EXPANDABLE_LIST: ...".
        - DO NOT use formats like:
          * Field[value]
          * Field [value]
          * FieldName[text]
          * FieldName (explanation) [ text ]  (no extra spaces inside brackets)
          * Date[Current: October 30, 2026]  (missing explanation parentheses)
        - Correct examples:
          * Date (Complete date of signing)[Current: 15 January 2024]
          * Lessor Name (Full legal name of lessor)[Current: Juan Dela Cruz]
          * Bank Account Details (Bank account details for monthly bank transfer)[Empty]
        - Incorrect examples (DO NOT USE):
          * Date[Current: October 30, 2026]
          * Lessor Name[Current: Juan Dela Cruz]
          * Bank Details Provided By Date[Current: November 15, 2026]
          * Government ID Number[Empty]
        - If the original template does not provide an explanation, add a short, clear explanation in parentheses, e.g., "Lessee Name (Full legal name of lessee)[Empty]".

        4. Date Field Handling - IMPORTANT:
        - ALWAYS combine separate day, month, and year fields into a single date field when they form a full date.
        - Example 1: "Day: [] Month: [] Year: []" → "Date (Complete date)[Empty]"
        - Example 2: "Day: [15] Month: [January] Year: [2024]" → "Date (Complete date)[Current: 15 January 2024]"

        SPECIFIC DATE EXAMPLES:
        ❌ INCORRECT (separate fields):
        - "Contract Day (Day of signing)[Current: 15]"
        - "Contract Month (Month of signing)[Current: January]"
        - "Contract Year (Year of signing)[Current: 2024]"
        ✓ CORRECT (combined field):
        - "Contract Date (Complete date of signing)[Current: 15 January 2024]"

        5. Field Types - CRITICAL:
        a) DROPDOWN Fields:
        - If there are two or more choices for a field, make it a Dropdown field
        - Format: "Field Name (Choose only one: option1/option2/etc.)[DROPDOWN: current_selection or Empty]"
        - Example: "Civil Status (Choose only one: Single/Married/Widowed/Divorced)[DROPDOWN: Empty]"
        b) EXPANDABLE LIST Fields:
        - For lists where the user can add more items; values MUST be comma-separated
        - Format: "Field Name/s (explanation)[EXPANDABLE_LIST: value1, value2, value3 or Empty]"

        6. Field Name Formatting - CRITICAL:
        - NEVER use parentheses in the field name
        - Use forward slash + 's' for plurals (e.g., "Witness/s")
        - Parentheses () ONLY for explanations
        - Examples:
          ✓ "Affiant Name/s (Full name of person/s making the affidavit)[Empty]"
          ✓ "Passport Number/s (Identification numbers from passports)[Empty]"
          ❌ "Affiant Name(s) ..."

        7. For fields with multiple entries:
        - Format: "Field Name/s (explanation)[Current: value1, value2, ...]"

        8. For empty fields:
        - Format: "Field Name (explanation)[Empty]"

        9. STRICT OUTPUT FORMAT:
        - Output MUST be a single paragraph, with fields separated by semicolons.
        - DO NOT use JSON or bullet points.
        - DO NOT use any format other than: Field Name (explanation)[text]
        - Ensure none of the fields use "Field[value]" or missing explanations like "Date[Current: ...]".
        - If the source text shows jumbled formats (e.g., "Date[Current: October 30, 2026]; Lessor Name[Current: ...]"), FIX them to the correct format with explanations:
          Example corrected:
          "Date (Complete date of signing)[Current: October 30, 2026]; Lessor Name (Full legal name of lessor)[Current: Juan Dela Cruz]; Lessor Address (Full address of lessor)[Current: 123 Pioneer Street, Pasig City]; Lessee Name (Full legal name of lessee)[Current: Nina Santos]; Unit Address (Address of leased unit)[Current: Unit 12-A, The Zenith Residences, Barangay San Antonio, Pasig City]; Original Lease Agreement Date (Date of original lease agreement)[Current: November 14, 2025]; Lease Commencement Date (Start date of lease)[Current: December 1, 2026]; Lease End Date (End date of lease)[Current: November 30, 2027]; Contractual Notice Cutoff Date (Date by which notice must be given)[Current: November 1, 2026]; New Monthly Rent Amount (Monthly rental amount)[Current: ₱26,000.00]; Bank Account Details (Bank account details for monthly bank transfer)[Empty]; Bank Details Provided By Date (Deadline to provide bank details)[Current: November 15, 2026]; Lessee Signature Date (Date of lessee's signature)[Empty]; Lessor Signature Date (Date of lessor's signature)[Empty]; Government ID Type (Type of ID for Nina Santos)[Empty]; Government ID Number (ID number for Nina Santos)[Empty]; Government ID Type (Type of ID for Juan Dela Cruz)[Empty]; Government ID Number (ID number for Juan Dela Cruz)[Empty]; Name of Notary Public (Full name of notary public)[Empty]; Notary Public For (Jurisdiction of the notary public)[Empty]; Commission No. (Notary commission number)[Empty]; Commission Expires (Notary commission expiry date)[Empty]; Roll of Attorneys No. (Attorney roll number)[Empty]; PTR No. (Professional tax receipt number)[Empty]; PTR Date Issued (Date PTR was issued)[Empty]; IBP No. (Integrated Bar of the Philippines number)[Empty]; IBP Date Issued (Date IBP was issued)[Empty]; Doc. No. (Document number)[Empty]; Page No. (Page number)[Empty]; Book No. (Book number)[Empty]; Series of (Year series of notarization)[Current: 2026]"

        Format your response as a single paragraph, with fields separated by semicolons.
        Do not use JSON format or bullet points.
        Include ALL fields that need input, whether they are currently filled or empty.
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
        9. If the given field values are not given, leave the field in the template as empty blank with lines
           - If a field value is empty, missing, or marked as "_______" in the request:
           - YOU MUST PRESERVE the original placeholder text exactly as it appears in the template.
           - DO NOT replace it with a blank line or remove the bracketed text.
           - Example: If the template has "_________________[Landlord's Name]" and the value is "[EMPTY]", KEEP "_________________[Landlord's Name]".
           - DO NOT use "N/A", "None", or "Empty".

 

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
    async def remove_chatbot_texts(self, template_content: str) -> str:
        """Clean a template by removing explanatory text and extract a suitable title."""
        try:
            print("[LLM] Cleaning template content...")
            
            prompt = f"""
            You are a template cleaning assistant. Extract ONLY the document template content from this text and generate an appropriate title.
                    
            INSTRUCTIONS:
            1. Remove all explanatory text, introductions, and non-template content
            2. Keep ALL formatting intact for the template itself
            3. Remove phrases like "Here's your template:", "I've created a template for you", etc.
            4. Preserve all placeholders and fields that need to be filled
            5. Generate an appropriate title for this template (e.g., "Employment Contract", "Deed of Sale", "Power of Attorney")
            6. Return the title on the first line prefixed with "TITLE: "
            7. Return the clean template content after the title, separated by a blank line
            
            Text to clean:
            {template_content}
            
            Response format:
            TITLE: [Appropriate title for the template]

            [Clean template content starts here...]
            """
            
            # Process with the language model
            # response = self.model.generate_content(
            #     prompt,
            #     generation_config=genai.types.GenerationConfig(
            #         temperature=0.1,  # Low temperature for deterministic output
            #         top_p=0.95,
            #         top_k=40,
            #         max_output_tokens=8192,  # Allow larger output for templates
            #     )
            # )
            response = self.model.generate_content(
                    prompt,
                    generation_config=GenerationConfig(  # Changed from genai.types.GenerationConfig
                        temperature=0.1,
                        top_p=0.95,
                        top_k=40,
                        max_output_tokens=8192,
                    )
                )
            
            if hasattr(response, 'text') and response.text:
                # Clean up response
                cleaned_response = response.text.strip()
                
                # Remove markdown code blocks if present
                if cleaned_response.startswith('```') and cleaned_response.endswith('```'):
                    cleaned_response = cleaned_response[3:-3].strip()
                
                # Extract title and content
                title = ""
                content = cleaned_response
                
                # Check if response follows the expected format
                lines = cleaned_response.split('\n')
                if lines and lines[0].strip().startswith("TITLE:"):
                    title = lines[0].replace("TITLE:", "").strip()
                    content = '\n'.join(lines[2:]).strip()  # Skip title line and blank line
                
                # Format as JSON
                result = json.dumps({
                    "title": title,
                    "content": content
                })
                
                return result
            else:
                raise ValueError("Model returned empty response")
                
        except Exception as e:
            # Add the centralized exception handler here
            self._handle_llm_exceptions(e)

            print(f"[ERROR] Template cleaning error: {str(e)}")
            raise ValueError(f"Failed to clean template: {str(e)}")
    async def analyze_template_for_suggestions(self, template_content: str) -> str:
        """Analyze a legal template and provide improvement suggestions without user input."""
        try:
            print("[LLM] Analyzing template for automatic suggestions...")
            
            prompt = f"""
            You are analyzing text to determine if it is a legal document template and provide suggestions if it is.

            **STEP 1: VALIDATION - IS THIS A LEGAL TEMPLATE?**

            First, determine if this is a valid legal document template (e.g., contract, agreement, deed, affidavit, petition, etc.).

            A valid legal template must have:
            - Legal document structure (sections, clauses, articles)
            - Legal terminology and formal language
            - Placeholders for parties, dates, amounts, or other variable information
            - Purpose related to legal transactions, agreements, or processes
            - Formal document formatting

            NOT valid legal templates:
            - Personal letters or casual correspondence
            - Business documents without legal implications
            - General text or articles
            - Marketing materials
            - Random text or gibberish
            - Educational content without legal document structure

            **STEP 2: RESPONSE FORMAT**

            If NOT a legal template, respond with:
            {{
            "is_legal_template": false,
            "reason": "Detailed explanation of why this is not a legal template"
            }}

            If it IS a legal template, respond with:
            {{
            "is_legal_template": true,
            "template_type": "Type of legal document (e.g., Employment Contract, Deed of Sale)",
            "suggestions": "Your paragraph of suggestions here.",
            "new_template": "THE COMPLETE IMPROVED LEGAL TEMPLATE HERE..."
            }}

            **FOR VALID LEGAL TEMPLATES - SUGGESTIONS REQUIREMENTS:**

            Provide a paragraph-form set of recommendations that:
            - reduce ambiguity
            - improve clarity
            - ensure fairness (avoid favoring any party)
            - strengthen structure and consistency
            - resolve unclear placeholders
            - make the template easier to use for people with little legal drafting experience

            Suggestions must be written in complete sentences forming a cohesive paragraph, not a list.

            Example format for suggestions:
            "The template would benefit from clearer definitions of key terms to avoid misinterpretation. Additionally, the structure should be reorganized with numbered sections for easier reference. The placeholder fields need more specific instructions about what information should be entered. The dispute resolution clause should be expanded to include mediation steps before arbitration. Finally, adding a definitions section at the beginning would help users understand technical legal terms used throughout the document."

            **FOR VALID LEGAL TEMPLATES - new_template REQUIREMENTS:**

            **CRITICAL NOTE - READ CAREFULLY:**
            The "new_template" field MUST contain the COMPLETE IMPROVED VERSION of the template, NOT just a summary or partial content.

            **MANDATORY REQUIREMENTS FOR new_template:**
            - MUST be a FULL, COMPLETE legal template document (not a summary or excerpt)
            - MUST incorporate ALL the suggestions mentioned in the "suggestions" field
            - MUST be the ENTIRE improved template from start to finish
            - MUST preserve ALL original content while making improvements
            - MUST be ready to use as a complete legal template

            **DO NOT:**
            - DO NOT provide just a summary or overview
            - DO NOT provide only the changed sections
            - DO NOT truncate or shorten the template
            - DO NOT provide "..." or ellipsis to indicate omitted content
            - DO NOT say "rest of the template remains the same"

            Requirements for the improved template:
            - preserve legal meaning
            - maintain neutrality (do not favor any party)
            - retain placeholders/blank fields (e.g., (Position), (Name), (Date), (________), (Witnesses))
            - change placeholders from  (e.g., [Position], [Name], [Date], [________], [Witnesses]) to (e.g., (Position), (Name), (Date), (________), (Witnesses))
            - improve structure, grammar, and clarity
            - avoid inserting any real names, numbers, dates, or locations
            - use plain text without markdown formatting
            - use regular dashes (-) for bullet points
            - use numbers (1., 2., etc.) for numbered lists

            The rewritten template must remain a valid legal template with all blank fields preserved.

            **TEXT TO ANALYZE:**
            {template_content}

            **YOUR RESPONSE (JSON format only, no additional text):**
            """
            
            response = self.model.generate_content(
                prompt,
                generation_config=GenerationConfig(
                    temperature=0.3,
                    top_p=0.95,
                    top_k=40,
                    max_output_tokens=8192,
                )
            )
            
            if hasattr(response, 'text') and response.text:
                response_text = response.text.strip()
                
                # Clean up response if it contains markdown code blocks
                if response_text.startswith('```') and response_text.endswith('```'):
                    response_text = response_text[3:-3].strip()
                    if response_text.startswith('json'):
                        response_text = response_text[4:].strip()
                
                # Validate JSON
                try:
                    parsed = json.loads(response_text)
                    
                    # Check if it's a legal template
                    if not parsed.get('is_legal_template', False):
                        # Return the rejection response
                        return json.dumps({
                            "is_legal_template": False,
                            "reason": parsed.get('reason', 'The provided content is not a legal template.')
                        })
                    
                    # Validate required fields for legal templates
                    required_fields = ['template_type', 'suggestions', 'new_template']
                    missing_fields = [field for field in required_fields if field not in parsed]
                    
                    if missing_fields:
                        raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")
                    
                    # Validate suggestions is a string (paragraph)
                    if not isinstance(parsed['suggestions'], str) or len(parsed['suggestions'].strip()) < 50:
                        raise ValueError("Suggestions must be a substantial paragraph")
                    
                    # **ENHANCED VALIDATION FOR new_template**
                    if not isinstance(parsed['new_template'], str) or len(parsed['new_template'].strip()) < 100:
                        raise ValueError("Improved template must be substantial")
                    
                    # **CRITICAL VALIDATION: Check if new_template appears to be a full template**
                    new_template = parsed['new_template']
                    
                    # Check for indicators that it's not a complete template
                    warning_signs = [
                        '...' in new_template and len(new_template) < 500,
                        'rest of the template' in new_template.lower(),
                        'remainder' in new_template.lower() and len(new_template) < 500,
                        'continues as' in new_template.lower(),
                        new_template.strip().endswith('...')
                    ]
                    
                    if any(warning_signs):
                        print("[WARNING] new_template appears to be incomplete or truncated")
                        raise ValueError("The improved template appears incomplete. Please provide the FULL template.")
                    
                    # Additional check: new_template should be at least 50% of original length
                    if len(new_template) < len(template_content) * 0.5:
                        print(f"[WARNING] new_template is significantly shorter than original ({len(new_template)} vs {len(template_content)})")
                        raise ValueError("The improved template is too short compared to the original. Please provide the COMPLETE improved template.")
                    
                    return response_text
                    
                except json.JSONDecodeError as je:
                    print(f"[ERROR] JSON parsing error: {je}")
                    raise ValueError(f"Failed to parse template analysis: Invalid JSON format")
            else:
                raise ValueError("Model returned empty response")
                
        except Exception as e:
            self._handle_llm_exceptions(e)
            print(f"[ERROR] Template suggestion error: {str(e)}")
            raise ValueError(f"Failed to analyze template: {str(e)}")
