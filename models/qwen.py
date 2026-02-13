import os
import re
from typing import List, Dict, Any, Optional, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Qwen:
     
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        max_new_tokens: int = 2048,
        temperature: float = 0.3,
        enable_thinking: bool = True,
        device_map: str = "auto",
        dtype: str = "auto"
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.enable_thinking = enable_thinking
        
        print(f"Loading Qwen model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device_map
        )
        print(f"Model loaded successfully on device: {self.model.device}")
    
    def _parse_thinking_content(self, output_ids: List[int]) -> Tuple[str, str]:
        try:    
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0
        
        thinking_content = self.tokenizer.decode(
            output_ids[:index], 
            skip_special_tokens=True
        ).strip("\n")
        content = self.tokenizer.decode(
            output_ids[index:], 
            skip_special_tokens=True
        ).strip("\n")
        
        return thinking_content, content
    
    @staticmethod
    def _normalize_output_format(output_text: str) -> str:
        normalized = output_text
        
        normalized = re.sub(r'(?<!\n)\n(2\.\s*REVIEW SCORE:)', r'\n\n\1', normalized)
        
        normalized = re.sub(r'(?<!\n)\n(3\.\s*REVIEW SCORE EXPLANATION:)', r'\n\n\1', normalized)
        
        return normalized
    
    def generate_review(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        if image_paths:
            print("Warning: Qwen 3 is not a multimodal model. Image inputs will be ignored.")
        
        messages = [
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        try:
            with torch.no_grad():
                # Prepare generation kwargs
                gen_kwargs = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": self.temperature > 0
                }
                
                # Only add sampling parameters when do_sample=True
                if self.temperature > 0:
                    gen_kwargs["temperature"] = self.temperature
                else:
                    # Explicitly set sampling params to None to override model defaults
                    # This prevents warnings about ignored sampling parameters
                    gen_kwargs["temperature"] = None
                    gen_kwargs["top_p"] = None
                    gen_kwargs["top_k"] = None
                
                generated_ids = self.model.generate(
                    **model_inputs,
                    **gen_kwargs
                )
            
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
            
            if self.enable_thinking:
                thinking_content, content = self._parse_thinking_content(output_ids)
                if return_thinking:
                    return {
                        "thinking": thinking_content,
                        "content": self._normalize_output_format(content)
                    }
                else:
                    return self._normalize_output_format(content)
            else:
                content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
                return self._normalize_output_format(content)
        
        except Exception as e:
            print(f"Error calling Qwen model: {e}")
            raise
    
    def __call__(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        return self.generate_review(prompt, image_paths, return_thinking)

