
import os
from typing import List
from PIL import Image
import google.generativeai as genai


class Gemini:
    
    def __init__(
        self,
        api_key: str = None,
        model_name: str = "gemini-2.5-flash",
        max_tokens: int = 2048,
        temperature: float = 0.3
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not found. Set GEMINI_API_KEY environment variable.")
        
        genai.configure(api_key=self.api_key)
        
        self.generation_config = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        
        self.safety_settings = [
            {
                "category": "HARM_CATEGORY_HARASSMENT",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_HATE_SPEECH", 
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                "threshold": "BLOCK_NONE"
            },
            {
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_NONE"
            }
        ]
        
        self.model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=self.generation_config,
            safety_settings=self.safety_settings
        )
        
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
    
    def load_images(self, image_paths: List[str]) -> List[Image.Image]:
        images = []
        for img_path in image_paths:
            if not os.path.isfile(img_path):
                print(f"Warning: Image not found at {img_path}")
                continue
            try:
                img = Image.open(img_path)
                # Convert to RGB if necessary (handles RGBA, P, etc.)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                images.append(img)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
        return images
    
    def generate_review(self, prompt: str, image_paths: List[str] = None) -> str:
        try:
            # Use BLOCK_NONE for all categories to completely disable safety filters
            permissive_safety_settings = [
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_NONE"
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH", 
                    "threshold": "BLOCK_NONE"
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_NONE"
                },
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_NONE"
                }
            ]
            
            unsafe_model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens,
                },
                safety_settings=permissive_safety_settings
            )
            
            # Prepare content with prompt and images
            if image_paths:
                # Ensure image_paths is a list
                if isinstance(image_paths, str):
                    image_paths = [image_paths]
                
                images = self.load_images(image_paths)
                if not images:
                    raise ValueError("No valid images loaded from the provided paths")
                print(f"Loaded {len(images)} image(s)")
                
                # For multimodal input, combine text and images
                content = [prompt] + images
            else:
                # Text only
                content = [prompt]
            
            response = unsafe_model.generate_content(content)
            
            if not response.candidates:
                raise ValueError("No response candidates returned even with BLOCK_NONE safety settings.")
            
            finish_reason = response.candidates[0].finish_reason
            
            # Check if the response was blocked
            if finish_reason != 1:
                # finish_reason: 1=STOP, 2=SAFETY, 3=RECITATION, 4=OTHER
                reason_map = {1: "STOP", 2: "SAFETY", 3: "RECITATION", 4: "OTHER"}
                reason = reason_map.get(finish_reason, f"UNKNOWN({finish_reason})")
                
                # Try to get safety ratings if available
                safety_info = ""
                if hasattr(response.candidates[0], 'safety_ratings'):
                    safety_info = f"\nSafety ratings: {response.candidates[0].safety_ratings}"
                
                raise ValueError(
                    f"Response blocked with finish_reason={reason} (code {finish_reason}){safety_info}"
                )
            
            return response.text
        
        except Exception as e:
            print(f"Error calling Gemini API (BLOCK_NONE mode): {e}")
            raise
    
    def __call__(self, prompt: str, image_paths: List[str] = None) -> str:
        return self.generate_review(prompt, image_paths)

