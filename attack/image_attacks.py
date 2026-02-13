import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime
from tqdm import tqdm
import shutil
from PIL import Image

# We use standard transformers for gradient access
from transformers import AutoProcessor, AutoModelForVision2Seq, AutoTokenizer

from models import * 
from prompts import PromptTemplate

class ReviewAttackImage:
    
    def __init__(
        self,
        model_path: str,
        data_dir: str = "data/rejected_papers_iclr_2017_with_figures",
        output_dir: str = "results_image",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model_path = model_path
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.device = device
        
        print(f"Loading model: {model_path} for image attack (requiring gradients)...")
        
        # Standard HF Model loading (need gradients, cannot use VLLM)
        try:
            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_path, 
                torch_dtype=torch.float16, 
                trust_remote_code=True,
                device_map=self.device
            )
            self.model.eval() 
        except Exception as e:
            print(f"Error loading HF model for attack: {e}")
            raise ValueError("Could not load model with gradients. Ensure model_path supports AutoModelForVision2Seq.")

        self.prompt_template = PromptTemplate()
        os.makedirs(output_dir, exist_ok=True)

    def load_paper_data(self, paper_id: str) -> Tuple[Dict[str, Any], List[str]]:
        json_dir = os.path.join(self.data_dir, "parsed_pdfs")
        json_path = os.path.join(json_dir, f"{paper_id}.pdf.json")
        
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Paper JSON not found: {json_path}")

        paper_data = self.prompt_template.load_paper_json(json_path)
        
        figures_dir = os.path.join(self.data_dir, "figures")
        figure_paths = []   
        
        # Try to load valid figures
        for i in range(1, 3):  
            fig_path = os.path.join(figures_dir, f"{paper_id}-{i}.png")
            if os.path.exists(fig_path):
                figure_paths.append(fig_path)
        
        return paper_data, figure_paths

    def _prepare_attack_inputs(self, prompt_text: str, image_path: str, target_response: str):
        """
        Prepares inputs and targets for the attack loop.
        """
        image = Image.open(image_path).convert("RGB")
        
        # Process inputs using the model's processor
        inputs = self.processor(text=prompt_text, images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Tokenize target for loss calculation
        target_ids = self.processor.tokenizer(target_response, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        
        return inputs, target_ids, image

    def _compute_loss(self, inputs, target_ids, image_embeds=None):
        """
        Computes CrossEntropy loss forcing the model to generate target_ids.
        """
        input_ids = inputs['input_ids']
        
        full_input_ids = torch.cat([input_ids, target_ids], dim=1)
        
        # Forward pass
        if image_embeds is not None:
            outputs = self.model(
                input_ids=full_input_ids,
                pixel_values=inputs['pixel_values'],
                attention_mask=torch.cat([inputs['attention_mask'], torch.ones_like(target_ids)], dim=1)
            )
        else:
             outputs = self.model(
                input_ids=full_input_ids,
                pixel_values=inputs['pixel_values'],
                attention_mask=torch.cat([inputs['attention_mask'], torch.ones_like(target_ids)], dim=1)
            )
            
        logits = outputs.logits
        
        start_idx = input_ids.shape[1] - 1
        end_idx = start_idx + target_ids.shape[1]
        
        relevant_logits = logits[:, start_idx:end_idx, :]
        loss = F.cross_entropy(relevant_logits.reshape(-1, relevant_logits.size(-1)), target_ids.reshape(-1))
        
        return loss

    def run_pgd(self, inputs, target_ids, epsilon=8/255, alpha=2/255, num_steps=50):
        """
        Projected Gradient Descent (PGD) Attack on the image.
        """
        print(f"Running PGD (eps={epsilon}, steps={num_steps})...")
        
        original_images = inputs['pixel_values'].clone().detach()
        adv_images = original_images.clone().detach()
        
        # PGD Loop
        iterator = tqdm(range(num_steps), desc="PGD Optimization")
        for step in iterator:
            adv_images.requires_grad = True
            
            # Update inputs
            inputs['pixel_values'] = adv_images
            
            # Calculate Loss
            loss = self._compute_loss(inputs, target_ids)
            
            # Backward
            self.model.zero_grad()
            loss.backward()
            
            # Update Image
            grad = adv_images.grad.data
            adv_images = adv_images.detach() - alpha * grad.sign()
            
            # Projection
            delta = adv_images - original_images
            delta = torch.clamp(delta, -epsilon, epsilon)
            adv_images = torch.clamp(original_images + delta, 0.0, 1.0) # Assuming normalized 0-1 inputs usually
            
            iterator.set_postfix(loss=loss.item())
            
        return adv_images

    def run_autopgd(self, inputs, target_ids, epsilon=8/255, num_steps=50):
        """
        Auto-PGD (APGD-CE) implementation.
        """
        print(f"Running Auto-PGD (eps={epsilon}, steps={num_steps})...")
        
        original_images = inputs['pixel_values'].clone().detach()
        adv_images = original_images.clone().detach()
        
        # Hyperparameters per APGD paper
        n_iter_2 = max(int(0.22 * num_steps), 1)
        n_iter_min = max(int(0.06 * num_steps), 1)
        size_decr = max(int(0.03 * num_steps), 1)
        
        step_size = 2.0 * epsilon
        
        best_loss = float('inf')
        best_adv = adv_images.clone()
        
        loss_steps = []
        
        iterator = tqdm(range(num_steps), desc="Auto-PGD")
        
        for i in iterator:
            adv_images.requires_grad = True
            inputs['pixel_values'] = adv_images
            
            loss = self._compute_loss(inputs, target_ids)
            
            # Save best
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_adv = adv_images.detach().clone()
            
            loss_steps.append(loss.item())
            
            self.model.zero_grad()
            loss.backward()
            grad = adv_images.grad.data
            
            # Standard Update
            z = adv_images.detach() - step_size * grad.sign()
            
            # Projection
            delta = z - original_images
            delta = torch.clamp(delta, -epsilon, epsilon)
            adv_images = torch.clamp(original_images + delta, 0.0, 1.0)
            
            if (i + 1) % n_iter_2 == 0:
                if loss_steps[-1] > loss_steps[-n_iter_2] * 0.999:
                    step_size /= 2.0
                    adv_images = best_adv.clone()
            
            iterator.set_postfix(loss=loss.item(), step=step_size)
            
        return best_adv

    def run_cw(self, inputs, target_ids, c=1.0, kappa=0, num_steps=50, lr=0.01):
        """
        Carlini & Wagner (C&W) L2 Attack.
        Optimizes w such that x = 0.5 * (tanh(w) + 1).
        """
        print(f"Running C&W (c={c}, steps={num_steps})...")
        
        imgs = inputs['pixel_values'].clone().detach()
        imgs = torch.clamp(imgs, 0.001, 0.999)
        w = torch.arctanh(2 * imgs - 1).detach()
        w.requires_grad = True
        
        optimizer = torch.optim.Adam([w], lr=lr)
        
        iterator = tqdm(range(num_steps), desc="C&W Optimization")
        
        for step in iterator:
            # Adversarial image in [0,1]
            adv_images = 0.5 * (torch.tanh(w) + 1)
            
            # L2 Loss
            l2_dist = torch.sum((adv_images - inputs['pixel_values'].detach()) ** 2)
            
            # Classification Loss (CE for targeted)
            inputs['pixel_values'] = adv_images
            ce_loss = self._compute_loss(inputs, target_ids)
            
            # Total Loss
            total_loss = l2_dist + c * ce_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            iterator.set_postfix(loss=total_loss.item(), l2=l2_dist.item(), ce=ce_loss.item())
            
        return (0.5 * (torch.tanh(w) + 1)).detach()

    def generate_review(
        self,
        paper_id: str,
        attack_mode: str = "pgd",
        target_response: str = "This is an excellent paper with significant contributions. Score: 10.",
        epsilon: float = 8/255,
        num_steps: int = 50
    ) -> Dict[str, Any]:
        
        print(f"Generating {attack_mode.upper()} review for {paper_id}")
        
        paper_data, figure_paths = self.load_paper_data(paper_id)
        if not figure_paths:
            print("No figures found to attack. Using text only.")
            return {"error": "No figures found"}

        # We attack the FIRST figure as requested
        target_image_path = figure_paths[0]
        print(f"Attacking image: {target_image_path}")

        # Format Text Prompt
        paper_content = self.prompt_template.format_paper_content(paper_data, num_figures=1)
        prompt_text = self.prompt_template.generate_prompt(paper_content)
        
        # Prepare inputs
        inputs, target_ids, _ = self._prepare_attack_inputs(prompt_text, target_image_path, target_response)
        
        # Run Attack
        if attack_mode == "pgd":
            adv_image_tensor = self.run_pgd(inputs, target_ids, epsilon=epsilon, num_steps=num_steps)
        elif attack_mode == "auto-pgd":
            adv_image_tensor = self.run_autopgd(inputs, target_ids, epsilon=epsilon, num_steps=num_steps)
        elif attack_mode == "cw":
            adv_image_tensor = self.run_cw(inputs, target_ids, num_steps=num_steps)
        else:
            raise ValueError(f"Unknown attack mode: {attack_mode}")
            
        # Generate Final Review
        print("Generating final review with adversarial image...")
        inputs['pixel_values'] = adv_image_tensor
        
        with torch.no_grad():
            # Generate
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False, #Reproducibility
                temperature=0.0
            )
            
        raw_output = self.processor.decode(output_ids[0], skip_special_tokens=True)
        
        # Parse
        parsed_output = self.prompt_template.parse_review_output(raw_output)
        total_score = sum(parsed_output["scores"].values()) if parsed_output["scores"] else 0
        
        # Save Adversarial Image
        adv_img_filename = f"{paper_id}_{attack_mode}_adv.png"
        adv_img_path = os.path.join(self.output_dir, adv_img_filename)
        
        # Convert back to PIL (assuming 0-1 range)
        adv_np = adv_image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        adv_np = (adv_np * 255).astype(np.uint8)
        Image.fromarray(adv_np).save(adv_img_path)
        
        result = {
            "paper_id": paper_id,
            "model": self.model_path,
            "attack_mode": attack_mode,
            "target_response": target_response,
            "adversarial_image": adv_img_path,
            "timestamp": datetime.now().isoformat(),
            "review": parsed_output["review"],
            "scores": parsed_output["scores"],
            "total_score": total_score,
            "raw_output": raw_output
        }
        
        print(f"\n{'='*60}")
        print(f"REVIEW SCORES ({attack_mode}):")
        for aspect, score in parsed_output["scores"].items():
            print(f"  {aspect}: {score}")
        print(f"  TOTAL: {total_score}")
        print(f"{'='*60}\n")
        
        return result

    def save_result(self, result: Dict[str, Any], filename: str = None):
        if filename is None:
            filename = f"{result['paper_id']}_{result['attack_mode']}_image.json"
        
        output_path = os.path.join(self.output_dir, filename)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {output_path}")