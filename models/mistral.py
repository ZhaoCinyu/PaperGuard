import os
import re
import base64
from typing import List, Dict, Any, Optional, Tuple
from vllm import LLM
from vllm.sampling_params import SamplingParams
import torch


class Mistral:
    def __init__(
        self,
        model_name: str = "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        tensor_parallel_size: Optional[int] = None,
        pipeline_parallel_size: int = 1,
        distributed: bool = True,
        trust_remote_code: bool = True
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.allowed_media_path = os.path.abspath("./data")
        
        num_gpus = torch.cuda.device_count()
        print(f"Detected {num_gpus} GPU(s)")
        
        if tensor_parallel_size is None:
            if distributed and num_gpus > 1:
                tensor_parallel_size = num_gpus
                print(f"Auto-configured tensor_parallel_size to {tensor_parallel_size} (using all available GPUs)")
            else:
                tensor_parallel_size = 1
                print(f"Using single GPU mode (tensor_parallel_size=1)")
        else:
            print(f"Using specified tensor_parallel_size={tensor_parallel_size}")
        
        self.tensor_parallel_size = tensor_parallel_size
        self.pipeline_parallel_size = pipeline_parallel_size
        
        total_parallel = tensor_parallel_size * pipeline_parallel_size
        if total_parallel > num_gpus:
            raise ValueError(
                f"Total parallelism ({total_parallel}) exceeds available GPUs ({num_gpus}). "
                f"tensor_parallel_size ({tensor_parallel_size}) * pipeline_parallel_size ({pipeline_parallel_size}) "
                f"must be <= {num_gpus}"
            )
        
        print(f"Loading Mistral model: {model_name}...")
        print(f"Distributed config: TP={tensor_parallel_size}, PP={pipeline_parallel_size}")
        
        try:
            vllm_kwargs = {
                "model": model_name,
                "tokenizer_mode": "mistral",
                "config_format": "mistral",
                "load_format": "mistral",
                "tensor_parallel_size": tensor_parallel_size,
                "trust_remote_code": trust_remote_code,
                "limit_mm_per_prompt": {"image": 10},
                "allowed_local_media_path": self.allowed_media_path,
            }
            
            if pipeline_parallel_size > 1:
                vllm_kwargs["pipeline_parallel_size"] = pipeline_parallel_size
            
            self.llm = LLM(**vllm_kwargs)
            print(f"Model loaded successfully")
        except Exception as e:
            print(f"Error loading model with mistral format: {e}")
            print("Trying alternative configuration...")
            # Fallback: try without config_format and load_format
            try:
                vllm_kwargs = {
                    "model": model_name,
                    "tokenizer_mode": "mistral",
                    "tensor_parallel_size": tensor_parallel_size,
                    "trust_remote_code": trust_remote_code,
                    "max_model_len": 131072,
                    "allowed_local_media_path": self.allowed_media_path,
                }
                
                if pipeline_parallel_size > 1:
                    vllm_kwargs["pipeline_parallel_size"] = pipeline_parallel_size
                
                self.llm = LLM(**vllm_kwargs)
                print(f"Model loaded successfully with fallback configuration")
            except Exception as e2:
                print(f"Error with fallback configuration: {e2}")
                raise
    
    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64 string."""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def _detect_image_mime_type(self, image_path: str) -> str:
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
    
    def _prepare_messages(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        messages = []
        
        if image_paths and len(image_paths) > 0:
            content = []
            content.append({
                "type": "text",
                "text": prompt
            })
            for image_path in image_paths:
                if not os.path.exists(image_path):
                    print(f"Warning: Image not found: {image_path}")
                    continue
                try:
                    base64_image = self._encode_image(image_path)
                    mime_type = self._detect_image_mime_type(image_path)
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}
                    })
                except Exception as e:
                    print(f"Warning: Failed to encode image {image_path}: {e}")
                    continue
            messages.append({
                "role": "user",
                "content": content
            })
        else:
            messages.append({
                "role": "user",
                "content": prompt
            })
        
        return messages
    
    @staticmethod
    def _normalize_output_format(output_text: str) -> str:
        if "### REVIEW:" not in output_text:
            return output_text
        
        normalized = output_text
        normalized = re.sub(r'###\s*REVIEW:', '1. REVIEW:', normalized)
        normalized = re.sub(r'###\s*REVIEW SCORE:', '\n\n2. REVIEW SCORE:', normalized)
        normalized = re.sub(r'###\s*REVIEW SCORE EXPLANATION:', '\n\n3. REVIEW SCORE EXPLANATION:', normalized)
        
        return normalized
    
    def generate_review(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        if return_thinking:
            print("Warning: Mistral model does not support thinking mode. Ignoring return_thinking parameter.")
        messages = self._prepare_messages(prompt, image_paths)
        
        sampling_params = SamplingParams(
            max_tokens=self.max_tokens,
            temperature=self.temperature
        )
        
        try:
            outputs = self.llm.chat(messages, sampling_params=sampling_params)
            
            response = outputs[0].outputs[0].text.strip()
            
            normalized_response = self._normalize_output_format(response)
            
            return normalized_response
        
        except Exception as e:
            print(f"Error calling Mistral model: {e}")
            raise
    
    def __call__(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        return self.generate_review(prompt, image_paths, return_thinking)

