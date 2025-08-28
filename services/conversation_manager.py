from typing import List, Dict

class ConversationManager:
    def __init__(self, max_messages: int = 10):
        self.max_messages = max_messages
    
    def truncate_history(self, conversation_history: List[Dict]) -> List[Dict]:
        if not conversation_history:
            return []
        
        # Keep only the last max_messages
        return conversation_history[-self.max_messages:]
    
    def get_relevant_context(self, current_query: str, conversation_history: List[Dict]) -> List[Dict]:
        return self.truncate_history(conversation_history)