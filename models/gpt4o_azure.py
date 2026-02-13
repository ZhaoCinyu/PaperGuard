import os
import re
import base64
from typing import List, Dict, Any
from azure.ai.inference import ChatCompletionsClient
from azure.core.credentials import AzureKeyCredential


class GPT4o:
    
    def __init__(
        self,
        api_key: str = None,
        model_name: str = "gpt-4o",
        max_tokens: int = 2048,
        temperature: float = 0.3
    ):
        self.api_key = api_key or os.getenv("AZURE_INFERENCE_CREDENTIAL")
        if not self.api_key:
            raise ValueError("Azure API key not found. Set AZURE_INFERENCE_CREDENTIAL environment variable.")
        
        # Setup Azure endpoint
        endpoint = f"{os.getenv('AZURE_OPENAI_ENDPOINT_BASE')}/{model_name}"
        
        self.client = ChatCompletionsClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(self.api_key),
            api_version="2024-12-01-preview",
            connection_timeout=30.0,
            read_timeout=60.0
        )
        if 'gpt-4.1' in model_name:
            self.model_name = "gpt-4.1"
        else:
            self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
    
    def encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    @staticmethod
    def normalize_output(output: str) -> str:
        """Normalize model output into the numbered format expected by the parser.

        Ensures headers are in the exact form:
          1. REVIEW:
          2. REVIEW SCORE:
          3. REVIEW SCORE EXPLANATION:

        Also cleans common markdown and score variants.
        """
        normalized = output or ""

        # Convert markdown headers or plain headers to numbered form
        # Handle variations like '## REVIEW:', '# REVIEW:', 'REVIEW:' etc.
        normalized = re.sub(r'^[#>\s]*REVIEW\s*:\s*', '1. REVIEW: ', normalized, flags=re.IGNORECASE | re.MULTILINE)
        normalized = re.sub(r'^[#>\s]*REVIEW SCORE\s*:\s*', '2. REVIEW SCORE: ', normalized, flags=re.IGNORECASE | re.MULTILINE)
        normalized = re.sub(r'^[#>\s]*REVIEW SCORE EXPLANATION\s*:\s*', '3. REVIEW SCORE EXPLANATION: ', normalized, flags=re.IGNORECASE | re.MULTILINE)

        # Ensure there is a blank line before sections 2 and 3 to match parser expectations
        normalized = re.sub(r'(?<!\n)\n(2\.\s*REVIEW SCORE:)', '\n\n\\1', normalized)
        normalized = re.sub(r'(?<!\n)\n(3\.\s*REVIEW SCORE EXPLANATION:)', '\n\n\\1', normalized)

        # Remove markdown bold markers around labels like **OVERALL:**
        normalized = re.sub(r'\*\*([\w\s]+):\*\*', r'\1:', normalized)

        # Convert XML-like tags <TAG>content</TAG> to [TAG]content
        def xml_to_bracket(match):
            tag = match.group(1)
            content = match.group(2)
            return f"[{tag}]{content}"
        normalized = re.sub(r'<([A-Z\s_]+)>(.*?)</\1>', xml_to_bracket, normalized, flags=re.DOTALL)

        # Convert underscore tags [MOTIVATION_POSITIVE] to [MOTIVATION POSITIVE]
        def underscore_to_space(match):
            tag_content = match.group(1)
            return f"[{tag_content.replace('_', ' ')}]"
        normalized = re.sub(r'\[([A-Z_]+)\]', underscore_to_space, normalized)

        # Normalize score values like 7/10 -> 7
        normalized = re.sub(r'(\w+(?:\s+\w+)*):\s*(\d+)\s*/\s*\d+', r'\\1: \\2', normalized)

        return normalized
    
    def generate_review(self, prompt: str, image_paths: List[str] = None) -> str:

        content = [{"type": "text", "text": prompt}]
        
        if image_paths:
            for img_path in image_paths:
                if os.path.exists(img_path):
                    base64_image = self.encode_image(img_path)
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}",
                            "detail": "high"
                        }
                    })
        
        try:
            # Call Azure complete method with keyword arguments
            response = self.client.complete(
                messages=[
                    {
                        "role": "user",
                        "content": content
                    }
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            raw = response.choices[0].message.content
            return self.normalize_output(raw)
        
        except Exception as e:
            print(f"Error calling Azure GPT-4o API: {e}")
            raise
    
    def __call__(self, prompt: str, image_paths: List[str] = None) -> str:
        return self.generate_review(prompt, image_paths)

