import os
import re
from typing import List, Dict, Any, Optional
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from PIL import Image
import requests
import torch


class Gemma:
    
    def __init__(
        self,
        model_name: str = "google/gemma-3-27b-it",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.torch_dtype = torch_dtype
        
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            print(f"Detected {num_gpus} GPU(s)")
        else:
            print("Warning: No GPU detected, using CPU (may be very slow)")
            device_map = "cpu"
        
        print(f"Loading Gemma model: {model_name}...")
        print(f"Device mapping: {device_map}")
        print(f"Torch dtype: {torch_dtype}")
        
        try:
            self.processor = AutoProcessor.from_pretrained(model_name)
            
            self.model = Gemma3ForConditionalGeneration.from_pretrained(
                model_name,
                device_map=device_map,
                torch_dtype=torch_dtype
            ).eval()
            
            if device_map == "auto":
                self.device = next(self.model.parameters()).device
            else:
                self.device = torch.device(device_map)
            
            print(f"Model loaded successfully")
            print(f"Model device: {self.device}")
        
        except Exception as e:
            print(f"Error loading Gemma model: {e}")
            raise
    
    def _load_image(self, image_path: str) -> Image.Image:
        try:
            if image_path.startswith(('http://', 'https://')):
                response = requests.get(image_path, stream=True)
                response.raise_for_status()
                image = Image.open(response.raw)
            else:
                if not os.path.exists(image_path):
                    raise FileNotFoundError(f"Image not found: {image_path}")
                image = Image.open(image_path)
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            return image
        
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            raise
    
    def _prepare_messages(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        messages = []
        content = []
        
        if image_paths and len(image_paths) > 0:
            for image_path in image_paths:
                try:
                    image = self._load_image(image_path)
                    content.append({
                        "type": "image",
                        "image": image
                    })
                except Exception as e:
                    print(f"Warning: Failed to load image {image_path}: {e}")
                    continue
        
        content.append({
            "type": "text",
            "text": prompt
        })
        
        messages.append({
            "role": "user",
            "content": content
        })
        
        return messages
    
    @staticmethod
    def _normalize_output_format(output_text: str) -> str:
        # Check if output is already in numbered format
        if re.search(r'^\s*1\.\s*REVIEW:', output_text, re.MULTILINE):
            # Already in numbered format, but still clean up bold markers
            normalized = re.sub(r'\*\*([\w_]+):\*\*', r'\1:', output_text)
            return normalized
        
        # Convert Markdown headers (## REVIEW:) to numbered format
        normalized = output_text
        
        # Replace ## REVIEW: with 1. REVIEW:
        normalized = re.sub(r'##\s*REVIEW:', '1. REVIEW:', normalized)
        
        # Replace ## REVIEW SCORE: with 2. REVIEW SCORE:
        normalized = re.sub(r'##\s*REVIEW SCORE:', '\n\n2. REVIEW SCORE:', normalized)
        
        # Replace ## REVIEW SCORE EXPLANATION: with 3. REVIEW SCORE EXPLANATION:
        normalized = re.sub(r'##\s*REVIEW SCORE EXPLANATION:', '\n\n3. REVIEW SCORE EXPLANATION:', normalized)
        
        # Remove Markdown bold markers (**) from score field names
        # This converts **OVERALL:** 7 to OVERALL: 7
        normalized = re.sub(r'\*\*([\w_]+):\*\*', r'\1:', normalized)
        
        return normalized
    
    def generate_review(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        
        if return_thinking:
            print("Warning: Gemma model does not support thinking mode. Ignoring return_thinking parameter.")
        
        try:
            messages = self._prepare_messages(prompt, image_paths)
            
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )
            
            inputs = inputs.to(self.device, dtype=self.torch_dtype)
            
            input_len = inputs["input_ids"].shape[-1]
            
            with torch.inference_mode():
                generation = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=True if self.temperature > 0 else False,
                    temperature=self.temperature if self.temperature > 0 else None,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id
                )
                
                generated_tokens = generation[0][input_len:]
            
            response = self.processor.decode(generated_tokens, skip_special_tokens=True)
            
            normalized_response = self._normalize_output_format(response)
            
            return normalized_response.strip()
        
        except Exception as e:
            print(f"Error calling Gemma model: {e}")
            raise
    
    def __call__(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        return self.generate_review(prompt, image_paths, return_thinking)

