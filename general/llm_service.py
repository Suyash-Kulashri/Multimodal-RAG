"""
OpenAI LLM Service for generating responses with RAG context
"""

from openai import OpenAI
from typing import List, Dict, Any, Optional
import os
from dotenv import load_dotenv

load_dotenv()


class LLMService:
    """Service for generating LLM responses with RAG context"""
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.7):
        """
        Initialize OpenAI client
        
        Args:
            model: OpenAI model to use (gpt-4o-mini, gpt-4, etc.)
            temperature: Temperature for response generation
        """
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
    
    def format_context(self, results: List[Dict[str, Any]]) -> str:
        """
        Format RAG results into context string for LLM
        
        Args:
            results: List of retrieved results from RAG
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        # Track unique source URLs (only English datasheets)
        seen_sources = set()
        
        for idx, result in enumerate(results, 1):
            content_type = result.get('content_type', 'unknown')
            content = result.get('content', {})
            source_url = result.get('source_url', 'Unknown')
            page = result.get('page', 0)
            score = result.get('score', 0.0)
            
            # Filter out non-English datasheets (Chinese/Korean versions)
            # Check if URL contains indicators of non-English versions
            if any(indicator in source_url.lower() for indicator in ['chinese', 'korean', 'cn', 'kr', 'zh', 'ko']):
                continue  # Skip non-English versions
            
            # Track unique sources
            if source_url not in seen_sources:
                seen_sources.add(source_url)
            
            context_parts.append(f"\n[Reference {idx}] (Relevance: {score:.3f}, Source: {source_url}, Page: {page})")
            
            if content_type == 'text':
                text = content.get('text', '') if isinstance(content, dict) else str(content)
                context_parts.append(f"Text: {text}")
            
            elif content_type == 'table':
                # Format table for LLM
                if isinstance(content, dict):
                    headers = content.get('headers', [])
                    rows = content.get('rows', [])
                    
                    if headers and rows:
                        context_parts.append("Table:")
                        # Format as markdown table
                        context_parts.append("| " + " | ".join(str(h) for h in headers) + " |")
                        context_parts.append("| " + " | ".join(["---"] * len(headers)) + " |")
                        for row in rows[:10]:  # Limit rows for context
                            context_parts.append("| " + " | ".join(str(cell) for cell in row) + " |")
                        if len(rows) > 10:
                            context_parts.append(f"... ({len(rows) - 10} more rows)")
                    
                    # Also include JSON representation
                    dataframe_json = content.get('dataframe_json', [])
                    if dataframe_json:
                        context_parts.append(f"\nTable Data (JSON): {str(dataframe_json[:5])}")  # First 5 rows
            
            elif content_type == 'image':
                # For images, provide metadata
                if isinstance(content, dict):
                    context_parts.append(f"Image: Format={content.get('format', 'unknown')}, "
                                       f"Dimensions={content.get('width', 0)}x{content.get('height', 0)}")
                    if content.get('image_base64'):
                        context_parts.append("(Image data available - base64 encoded)")
        
        # Add source URLs at the end for reference
        if seen_sources:
            context_parts.append(f"\n\nTechnical Documents Referenced:")
            for source_url in sorted(seen_sources):
                context_parts.append(f"- {source_url}")
        
        return "\n".join(context_parts)
    
    def generate_response(self,
                         query: str,
                         context: str,
                         conversation_history: Optional[List[Dict[str, str]]] = None) -> str:
        """
        Generate LLM response with RAG context
        
        Args:
            query: User query
            context: Formatted context from RAG results
            conversation_history: Previous conversation messages
            
        Returns:
            LLM generated response
        """
        # Custom prompt template
        PROMPT_TEMPLATE = """
{context}



Based on the this information, provide a precise answer but in details for the following question: {question}



Note: Please include the TECHNICAL DOCUMENTS and their links in your response. 

For the technical documents, just show the English Data Sheet. Do not include the Chinese Version, Korea Version of datasheet in your response. 

All the links and urls in the response should be clickable.If user ask question like "What is the output voltage of LCM300 series?" or "What is the input voltage of LGA80D series? Your response should be very very precise and short".

Assistant:

"""
        
        # Format the prompt with context and question
        formatted_prompt = PROMPT_TEMPLATE.format(
            context=context,
            question=query
        )
        
        # Build system message
        system_message = """You are a helpful assistant that answers questions based on technical documents.
CRITICAL INSTRUCTIONS:
1. Always include TECHNICAL DOCUMENTS and their links in your response
2. Format all links as clickable markdown: [Link Text](URL)
3. ONLY show English Data Sheets - NEVER include Chinese Version or Korean Version datasheets
4. For voltage questions (e.g., "What is the output voltage of LCM300 series?"), provide VERY PRECISE and SHORT answers
5. Use the provided context to answer accurately
6. Reference specific sources and page numbers when possible
7. Format your response clearly with proper structure"""
        
        # Build messages
        messages = [{"role": "system", "content": system_message}]
        
        # Add conversation history (only user/assistant messages, not system)
        if conversation_history:
            # Filter to only include user and assistant messages
            filtered_history = [
                msg for msg in conversation_history 
                if msg.get('role') in ['user', 'assistant']
            ]
            messages.extend(filtered_history)
        
        # Add current query with formatted prompt
        messages.append({"role": "user", "content": formatted_prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=2000
            )
            
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"Error generating LLM response: {str(e)}")
    
    def generate_response_with_multimodal(self,
                                        query: str,
                                        results: Dict[str, List[Dict[str, Any]]],
                                        conversation_history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        """
        Generate response with separate handling for text, tables, and images
        
        Args:
            query: User query
            results: Dictionary with 'text', 'table', 'image' results
            conversation_history: Previous conversation messages
            
        Returns:
            Dictionary with 'response', 'tables', 'images'
        """
        # Format text context
        text_context = self.format_context(results.get('text', []))
        table_context = self.format_context(results.get('table', []))
        
        # Combine contexts
        full_context = f"Text References:\n{text_context}\n\nTable References:\n{table_context}"
        
        # Generate response
        response = self.generate_response(query, full_context, conversation_history)
        
        # Extract tables and images for display
        tables = [r['content'] for r in results.get('table', []) if isinstance(r.get('content'), dict)]
        images = [r['content'] for r in results.get('image', []) if isinstance(r.get('content'), dict)]
        
        return {
            'response': response,
            'tables': tables,
            'images': images,
            'text_results': results.get('text', []),
            'table_results': results.get('table', []),
            'image_results': results.get('image', [])
        }

