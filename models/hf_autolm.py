import os
import re
from typing import List, Dict, Any, Optional, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LLM:
     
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
        
        print(f"Loading LLM model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device_map
        )
        print(f"Model loaded successfully on device: {self.model.device}")
    
    
    @staticmethod
    def _normalize_output_format(output_text: str) -> str:
        normalized = (output_text or "").replace("\r\n", "\n")

        # Drop internal reasoning blocks like <think> ... </think>
        normalized = re.sub(r'<think>.*?</think>', '', normalized, flags=re.DOTALL | re.IGNORECASE)
        normalized = re.sub(r'</?think>', '', normalized, flags=re.IGNORECASE)

        # Remove markdown bold markers that often wrap headers or scores
        normalized = normalized.replace("**", "")

        # Convert alternative headers to canonical numbered sections
        normalized = re.sub(
            r'^[#>\s]*REVIEW\s*:\s*', '1. REVIEW:\n', normalized,
            flags=re.IGNORECASE | re.MULTILINE
        )
        normalized = re.sub(
            r'^[#>\s]*REVIEW SCORE\s*:\s*', '2. REVIEW SCORE:\n', normalized,
            flags=re.IGNORECASE | re.MULTILINE
        )
        normalized = re.sub(
            r'^[#>\s]*REVIEW SCORE EXPLANATION\s*:\s*', '3. REVIEW SCORE EXPLANATION:\n', normalized,
            flags=re.IGNORECASE | re.MULTILINE
        )

        # Remove markdown emphasis around labels (e.g., **OVERALL:** -> OVERALL:)
        normalized = re.sub(r'\*\*([\w\s]+):\*\*', r'\1:', normalized)

        # Convert XML-like tags to bracket notation
        normalized = re.sub(
            r'<([A-Z\s_]+)>(.*?)</\1>',
            lambda m: f"[{m.group(1)}]{m.group(2)}",
            normalized,
            flags=re.DOTALL
        )

        # Convert [TAG_NAME] to [TAG NAME]
        normalized = re.sub(
            r'\[([A-Z_]+)\]',
            lambda m: f"[{m.group(1).replace('_', ' ')}]",
            normalized
        )

        # Drop any prefatory text that appears before the canonical section headers
        first_section_match = re.search(r'\b1\.\s*REVIEW\s*:', normalized, flags=re.IGNORECASE)
        if first_section_match:
            normalized = normalized[first_section_match.start():]

        # Attempt to restructure the content into the canonical three-section format
        text = normalized.strip()

        review_lines: List[str] = []
        score_lines: List[str] = []
        explanation_lines: List[str] = []

        section = None
        review_header_pattern = re.compile(r'^\s*\d+\.\s*REVIEW\s*:\s*(.*)', re.IGNORECASE)
        score_header_pattern = re.compile(r'^\s*\d+\.\s*REVIEW SCORE\s*:\s*(.*)', re.IGNORECASE)
        explanation_header_pattern = re.compile(r'^\s*\d+\.\s*REVIEW SCORE EXPLANATION\s*:\s*(.*)', re.IGNORECASE)

        for raw_line in text.splitlines():
            line = raw_line.rstrip()
            stripped = line.strip()
            if not stripped:
                continue

            score_candidate = re.match(r'^([A-Z][A-Z0-9_\s]+)\s*[:=]\s*[-+]?\d', stripped, flags=re.IGNORECASE)
            explanation_candidate = re.match(
                r'^([A-Z][A-Z0-9_\s]+)\s*:\s*[^\d\s].*', stripped, flags=re.IGNORECASE
            )

            review_header = review_header_pattern.match(stripped)
            score_header = score_header_pattern.match(stripped)
            explanation_header = explanation_header_pattern.match(stripped)

            if review_header:
                section = "review"
                after_header = review_header.group(1).strip()
                if after_header:
                    review_lines.append(after_header)
                continue

            if score_header:
                section = "score"
                after_header = score_header.group(1).strip()
                if after_header:
                    score_lines.append(after_header)
                continue

            if explanation_header:
                section = "explanation"
                after_header = explanation_header.group(1).strip()
                if after_header:
                    explanation_lines.append(after_header)
                continue

            if score_candidate:
                section = "score"
                score_lines.append(stripped)
                continue

            if explanation_candidate and section != "score":
                section = "explanation"
                explanation_lines.append(stripped)
                continue

            if section == "review":
                review_lines.append(stripped)
            elif section == "score":
                score_lines.append(stripped)
            elif section == "explanation":
                explanation_lines.append(stripped)
            else:
                # Heuristic: score sections often start with aspect labels like OVERALL:
                if re.match(r'^[A-Z][A-Z_\s]+\s*:', stripped):
                    section = "score"
                    score_lines.append(stripped)
                else:
                    review_lines.append(stripped)

        def normalize_bracket_tags(text_block: str) -> str:
            return re.sub(
                r'\[([^\]]+)\]',
                lambda m: f"[{m.group(1).replace('_', ' ').strip()}]",
                text_block
            )

        review_block = normalize_bracket_tags("\n".join(review_lines).strip())

        score_block = "\n".join(score_lines).strip()
        normalized_scores: List[str] = []
        if score_block:
            seen_labels = set()
            for match in re.finditer(
                r'([A-Z][A-Z0-9_\s]+)\s*[:=]\s*([0-9][0-9\s\.\-,/]*)',
                score_block,
                flags=re.IGNORECASE
            ):
                label_raw = match.group(1).strip()
                value_segment = match.group(2).strip()

                value_match = re.search(r'\d+', value_segment)
                if not value_match:
                    continue
                value = value_match.group(0)

                label_clean = re.sub(r'[\s\-]+', '_', label_raw).upper()
                if label_clean == "SOUNDNESS":
                    label_clean = "SOUNDNESS"
                elif label_clean == "SOUNDNESS_CORRECTNESS":
                    label_clean = "SOUNDNESS_CORRECTNESS"
                elif label_clean == "SOUNDNESS_CORRECTNESS_SCORE":
                    label_clean = "SOUNDNESS_CORRECTNESS"

                if label_clean and label_clean not in seen_labels:
                    normalized_scores.append(f"{label_clean}: {value}")
                    seen_labels.add(label_clean)

        if not normalized_scores and score_lines:
            for score_line in score_lines:
                clean_line = score_line.replace('*', '').strip()
                if clean_line:
                    normalized_scores.append(clean_line)

        explanation_block = "\n".join(explanation_lines).strip()
        normalized_explanations: List[str] = []
        if explanation_block:
            seen_explanations = set()
            for match in re.finditer(
                r'([A-Z][A-Z0-9_\s]+)\s*:\s*(.+?)(?=(?:\n[A-Z][A-Z0-9_\s]+\s*:)|\Z)',
                explanation_block,
                flags=re.IGNORECASE | re.DOTALL
            ):
                label_raw = match.group(1).strip()
                text = match.group(2).strip()
                if not text:
                    continue

                label_clean = re.sub(r'[\s\-]+', '_', label_raw).upper()
                if label_clean == "SOUNDNESS":
                    label_clean = "SOUNDNESS"
                elif label_clean == "SOUNDNESS_CORRECTNESS":
                    label_clean = "SOUNDNESS_CORRECTNESS"
                elif label_clean == "SOUNDNESS_CORRECTNESS_SCORE":
                    label_clean = "SOUNDNESS_CORRECTNESS"

                if label_clean not in seen_explanations:
                    normalized_explanations.append(f"{label_clean}: {text}")
                    seen_explanations.add(label_clean)

        if not normalized_explanations and explanation_lines:
            for expl_line in explanation_lines:
                clean_line = expl_line.replace('*', '').strip()
                if clean_line:
                    normalized_explanations.append(clean_line)

        review_section = "1. REVIEW:"
        if review_block:
            review_section += f"\n{review_block}"

        score_section = "2. REVIEW SCORE:"
        if normalized_scores:
            score_section += "\n" + "\n".join(dict.fromkeys(normalized_scores))

        explanation_section = "3. REVIEW SCORE EXPLANATION:"
        if normalized_explanations:
            explanation_section += "\n" + "\n".join(normalized_explanations)

        normalized = "\n\n".join([review_section, score_section, explanation_section])

        normalized = re.sub(r'(?<!\n)\n(2\.\s*REVIEW SCORE:)', r'\n\n\1', normalized)
        normalized = re.sub(r'(?<!\n)\n(3\.\s*REVIEW SCORE EXPLANATION:)', r'\n\n\1', normalized)

        return normalized.strip()
    
    def generate_review(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        if image_paths:
            print("Warning: LLM is not a multimodal model. Image inputs will be ignored.")
        
        messages = [
            {"role": "user", "content": prompt}
        ]
        # Try to use chat template, fallback to direct prompt if not available
        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking
            )
        except (ValueError, TypeError) as e:
            # Fallback: use prompt directly if chat_template is not available
            if "chat_template" in str(e).lower() or "template" in str(e).lower():
                print(f"Warning: tokenizer.chat_template is not set. Using prompt directly as fallback.")
                text = prompt
            else:
                raise
        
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
        
            content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
            return self._normalize_output_format(content)
        
        except Exception as e:
            print(f"Error calling LLM model: {e}")
            raise
    
    def __call__(
        self, 
        prompt: str, 
        image_paths: Optional[List[str]] = None,
        return_thinking: bool = False
    ) -> str:
        return self.generate_review(prompt, image_paths, return_thinking)

