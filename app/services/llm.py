import os
from typing import List
from groq import Groq
from app.config import settings

class GroqLLM:
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or settings.GROQ_API_KEY
        self.model = model or settings.GROQ_MODEL
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Groq client."""
        try:
            if not self.api_key:
                raise Exception("Groq API key not provided")
            
            self.client = Groq(api_key=self.api_key)
            
        except Exception as e:
            print(f"Warning: Failed to initialize Groq client: {str(e)}")
            print("LLM functionality will be disabled. Please check your GROQ_API_KEY in .env file")
            self.client = None
    
    def generate_response(self, 
                         query: str, 
                         context: List[str], 
                         max_tokens: int = None,
                         temperature: float = None) -> str:
        """Generate a response using Groq LLM."""
        try:
            if not self.client:
                return "LLM service is not available. Please check your GROQ_API_KEY configuration."
            
            max_tokens = max_tokens or settings.MAX_TOKENS
            temperature = temperature or settings.TEMPERATURE
            
            # Prepare the prompt with context
            prompt = self._build_prompt(query, context)
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=1,
                stream=False
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _build_prompt(self, query: str, context: List[str]) -> str:
        """Build the prompt with context and query."""
        # Ensure context is a list of strings
        if not isinstance(context, list):
            context = []
        
        # Convert all context items to strings
        context_strings = []
        for i, ctx in enumerate(context):
            if isinstance(ctx, str):
                context_strings.append(f"Context {i+1}: {ctx}")
            else:
                context_strings.append(f"Context {i+1}: {str(ctx)}")
        
        context_text = "\n\n".join(context_strings)
        
        prompt = f"""Based on the following context, please answer the question. If the answer cannot be found in the context, say "I cannot find the answer in the provided context."

Context:
{context_text}

Question: {query}

Answer:"""
        
        return prompt
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the LLM."""
        return """You are a helpful AI assistant that answers questions based on provided context. 

Guidelines:
1. Only answer based on the information provided in the context
2. If the answer is not in the context, say "I cannot find the answer in the provided context"
3. Be concise but comprehensive
4. Use the context to provide accurate and relevant answers
5. If asked about specific details, refer to the exact information from the context
6. Maintain a helpful and professional tone"""
    
    def generate_streaming_response(self, 
                                  query: str, 
                                  context: List[str],
                                  max_tokens: int = None,
                                  temperature: float = None):
        """Generate a streaming response using Groq LLM."""
        try:
            if not self.client:
                return None
            
            max_tokens = max_tokens or settings.MAX_TOKENS
            temperature = temperature or settings.TEMPERATURE
            
            # Prepare the prompt with context
            prompt = self._build_prompt(query, context)
            
            # Generate streaming response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=1,
                stream=True
            )
            
            return response
            
        except Exception as e:
            print(f"Error generating streaming response: {str(e)}")
            return None
    
    def test_connection(self) -> bool:
        """Test the connection to Groq API."""
        try:
            if not self.client:
                return False
            
            # Simple test call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=10
            )
            return True
            
        except Exception as e:
            print(f"Connection test failed: {str(e)}")
            return False 