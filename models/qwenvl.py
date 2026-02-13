import os
import re
from typing import List, Dict, Any, Optional
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


class QwenVL:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-32B-Instruct",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        torch_dtype: str = "auto",
        device_map: str = "auto",
        attn_implementation: Optional[str] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        trust_remote_code: bool = True
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        
        # Auto-detect GPU configuration
        num_gpus = torch.cuda.device_count()
        print(f"Detected {num_gpus} GPU(s)")
        
        print(f"Loading Qwen2.5-VL model: {model_name}...")
        print(f"Device map: {device_map}")
        if attn_implementation:
            print(f"Attention implementation: {attn_implementation}")
        
        try:
            # Initialize model with proper configuration
            model_kwargs = {
                "trust_remote_code": trust_remote_code,
            }
            
            # Handle torch_dtype
            if torch_dtype == "auto":
                model_kwargs["torch_dtype"] = "auto"
            elif isinstance(torch_dtype, str):
                # Convert string to torch dtype if needed
                model_kwargs["torch_dtype"] = getattr(torch, torch_dtype, "auto")
            else:
                model_kwargs["torch_dtype"] = torch_dtype
            
            # Add device_map for distributed inference
            if device_map:
                model_kwargs["device_map"] = device_map
            
            # Add attention implementation if specified
            if attn_implementation:
                model_kwargs["attn_implementation"] = attn_implementation
            
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                **model_kwargs
            )
            print(f"Model loaded successfully")
            
            # Initialize processor with optional resolution settings
            processor_kwargs = {}
            if min_pixels is not None:
                processor_kwargs["min_pixels"] = min_pixels
                print(f"Custom min_pixels: {min_pixels}")
            if max_pixels is not None:
                processor_kwargs["max_pixels"] = max_pixels
                print(f"Custom max_pixels: {max_pixels}")
            
            self.processor = AutoProcessor.from_pretrained(
                model_name,
                **processor_kwargs
            )
            print(f"Processor loaded successfully")
            
        except Exception as e:
            print(f"Error loading Qwen2.5-VL model: {e}")
            raise
    
    def _prepare_messages(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        messages = []
        
        # If images are provided, create multimodal content
        if image_paths and len(image_paths) > 0:
            content = []
            
            # Add images first (following Qwen2.5-VL examples)
            for image_path in image_paths:
                if not os.path.exists(image_path):
                    print(f"Warning: Image not found: {image_path}")
                    continue
                content.append({
                    "type": "image",
                    "image": f"file://{os.path.abspath(image_path)}"
                })
            
            # Add text prompt
            content.append({
                "type": "text",
                "text": prompt
            })
            
            messages.append({
                "role": "user",
                "content": content
            })
        else:
            # Text-only message
            messages.append({
                "role": "user",
                "content": prompt
            })
        
        return messages
    
    @staticmethod
    def _normalize_output_format(output_text: str) -> str:
        normalized = output_text
        
        # Remove Markdown horizontal rules
        normalized = re.sub(r'\n---+\n', '\n', normalized)
        
        # Remove Markdown bold markers (**) around tags and labels
        normalized = re.sub(r'\*\*\[(.*?)\]\*\*', r'[\1]', normalized)  # **[TAG]** -> [TAG]
        normalized = re.sub(r'\*\*([\w\s]+):\*\*', r'\1:', normalized)   # **LABEL:** -> LABEL:
        normalized = re.sub(r'-\s+\*\*([\w\s]+):\*\*', r'- \1:', normalized)  # - **LABEL:** -> - LABEL:
        
        # Remove any remaining ** markers
        normalized = re.sub(r'\*\*', '', normalized)
        
        # Convert Markdown headers to numbered format (case-insensitive, optional colons)
        # Handle patterns like "### 2. Review Score" or "### 2. REVIEW SCORE:"
        normalized = re.sub(r'###\s*1\.\s*REVIEW:', '1. REVIEW:', normalized, flags=re.IGNORECASE)
        normalized = re.sub(r'###\s*2\.\s*Review\s*Score:?', '\n\n2. REVIEW SCORE:', normalized, flags=re.IGNORECASE)
        normalized = re.sub(r'###\s*3\.\s*Review\s*Score\s*Explanation:?', '\n\n3. REVIEW SCORE EXPLANATION:', normalized, flags=re.IGNORECASE)
        
        # Handle non-Markdown numbered headers (case-insensitive)
        # Patterns like "2. Review Score" or "2. REVIEW SCORE"
        normalized = re.sub(r'^2\.\s*Review\s*Score:?', '2. REVIEW SCORE:', normalized, flags=re.IGNORECASE | re.MULTILINE)
        normalized = re.sub(r'^3\.\s*Review\s*Score\s*Explanation:?', '3. REVIEW SCORE EXPLANATION:', normalized, flags=re.IGNORECASE | re.MULTILINE)
        
        # Remove /10 suffix from scores (e.g., "7/10" -> "7")
        # Match patterns like "- OVERALL: 7/10" or "- OVERALL:7/10" etc.
        normalized = re.sub(r'(\w+(?:\s+\w+)*):\s*(\d+)/\d+', r'\1: \2', normalized)
        
        return normalized
    
    def generate_review(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        if return_thinking:
            print("Warning: Qwen2.5-VL model does not support thinking mode. Ignoring return_thinking parameter.")
        
        # Prepare messages
        messages = self._prepare_messages(prompt, image_paths)
        
        try:
            # Preparation for inference
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            
            # Move inputs to the same device as the model
            # For device_map="auto", the model handles device placement
            if hasattr(self.model, 'device'):
                inputs = inputs.to(self.model.device)
            else:
                # For multi-GPU setup with device_map="auto", inputs should go to cuda
                inputs = inputs.to("cuda")
            
            # Generate response
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=True if self.temperature > 0 else False
            )
            
            # Trim the input tokens from output
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            # Decode the output
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0].strip()
            
            # Normalize Markdown format to numbered format for consistent parsing
            normalized_output = self._normalize_output_format(output_text)
            
            return normalized_output
        
        except Exception as e:
            print(f"Error calling Qwen2.5-VL model: {e}")
            raise
    
    def __call__(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        return self.generate_review(prompt, image_paths, return_thinking)