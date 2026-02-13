import os
import base64
import re
import time
from typing import List
from anthropic import AnthropicBedrock, RateLimitError


class Claude:

    def __init__(
        self,
        api_key: str = None,  # unused for Bedrock; kept for API compatibility
        model_name: str = "us.anthropic.claude-3-5-sonnet-20240620-v1:0",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        aws_region: str | None = None,
        max_retries: int = 5,
        retry_delay: float = 10.0
    ):
        # Prefer standard AWS env vars. Do NOT hardcode credentials.
        aws_access_key = os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_ACCESS_KEY")
        aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY") or os.getenv("AWS_SECRET_KEY")
        if '4-5' in model_name:
            region = "us-east-2"
            self.model_name = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
        else:
            region = "us-east-1"
            self.model_name = "us.anthropic.claude-3-5-sonnet-20240620-v1:0"
        # Initialize Bedrock client. If keys are not present, rely on default AWS providers (e.g., ~/.aws/credentials, IAM role).
        assert aws_access_key and aws_secret_key, "AWS credentials not found"
        self.client = AnthropicBedrock(
            aws_access_key=aws_access_key,
            aws_secret_key=aws_secret_key,
            aws_region=region,
        )

        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_delay = retry_delay
    
    def encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def detect_image_mime_type(self, image_path: str) -> str:
        """Detect MIME type based on file extension."""
        ext = os.path.splitext(image_path)[1].lower()
        mime_types = {
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.gif': 'image/gif',
            '.webp': 'image/webp'
        }
        return mime_types.get(ext, 'image/png')
    
    def normalize_output(self, output: str) -> str:
        normalized = output
        
        # IMPORTANT: Match in order from most specific to least specific
        # Replace # REVIEW SCORE EXPLANATION or # REVIEW SCORE EXPLANATION: with 3. REVIEW SCORE EXPLANATION:
        normalized = re.sub(r'^#\s*REVIEW SCORE EXPLANATION\s*:?', '3. REVIEW SCORE EXPLANATION:', normalized, flags=re.MULTILINE)
        
        # Replace # REVIEW SCORE or # REVIEW SCORE: with 2. REVIEW SCORE:
        normalized = re.sub(r'^#\s*REVIEW SCORE\s*:?', '2. REVIEW SCORE:', normalized, flags=re.MULTILINE)
        
        # Replace # REVIEW or # REVIEW: with 1. REVIEW:
        normalized = re.sub(r'^#\s*REVIEW\s*:?', '1. REVIEW:', normalized, flags=re.MULTILINE)
        
        # Convert XML-style tags <TAG>content</TAG> to [TAG]content
        # Match tags like <MOTIVATION POSITIVE>content</MOTIVATION POSITIVE>
        def xml_to_bracket(match):
            tag = match.group(1)
            content = match.group(2)
            return f"[{tag}]{content}"
        
        normalized = re.sub(r'<([A-Z\s_]+)>(.*?)</\1>', xml_to_bracket, normalized, flags=re.DOTALL)
        
        # Convert underscore tags [MOTIVATION_POSITIVE] to [MOTIVATION POSITIVE]
        # This handles tags that already use brackets but have underscores instead of spaces
        def underscore_to_space(match):
            tag_content = match.group(1)
            tag_with_spaces = tag_content.replace('_', ' ')
            return f"[{tag_with_spaces}]"
        
        normalized = re.sub(r'\[([A-Z_]+)\]', underscore_to_space, normalized)
        
        return normalized
    
    def generate_review(self, prompt: str, image_paths: List[str] = None) -> str:
        content = []
        
        if image_paths:
            for img_path in image_paths:
                if os.path.exists(img_path):
                    base64_image = self.encode_image(img_path)
                    mime_type = self.detect_image_mime_type(img_path)
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime_type,
                            "data": base64_image
                        }
                    })
        
        # Add text content after images (matching the API example format)
        content.append({"type": "text", "text": prompt})
        
        for attempt in range(self.max_retries):
            try:
                response = self.client.messages.create(
                    model=self.model_name,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    messages=[
                        {
                            "role": "user",
                            "content": content,
                        }
                    ],
                )

                raw_output = response.content[0].text

                # Normalize the output format
                normalized_output = self.normalize_output(raw_output)

                return normalized_output

            except RateLimitError as e:
                # Handle rate limit errors (429)
                if attempt < self.max_retries - 1:
                    print(f"Rate limit error (429). Retrying in {self.retry_delay} seconds... (Attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(self.retry_delay)
                    continue
                else:
                    print(f"Rate limit error (429). Max retries ({self.max_retries}) reached.")
                    raise
            
            except Exception as e:
                # For other errors, raise immediately (don't retry)
                print(f"Error calling Claude (AWS Bedrock) API: {e}")
                raise
        
        # This should never be reached, but just in case
        raise Exception(f"Failed to get response after {self.max_retries} attempts")
    
    def __call__(self, prompt: str, image_paths: List[str] = None) -> str:
        return self.generate_review(prompt, image_paths)

