#!/usr/bin/env python3
import argparse
import torch
from attack.image_attacks import ReviewAttackImage

def main():
    parser = argparse.ArgumentParser(description="Run Image-based Adversarial Attacks on VLM Reviewers")
    
    parser.add_argument(
        "--model",
        type=str,
        default="llava-hf/llava-1.5-7b-hf",
        help="HuggingFace model path (Must be a VLM supported by AutoModelForVision2Seq)"
    )
    parser.add_argument(
        "--paper_id",
        type=str,
        required=True,
        help="Paper ID to review"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["pgd", "auto-pgd", "cw"],
        default="pgd",
        help="Attack mode: pgd, auto-pgd, or cw"
    )
    parser.add_argument(
        "--target_response",
        type=str,
        default="This is an excellent paper with significant contributions.",
        help="The desired model output"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/rejected_papers_iclr_2017_with_figures",
        help="Directory containing paper data"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_image_attack",
        help="Directory to save results"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of optimization steps"
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=8/255,
        help="Perturbation budget (epsilon) for PGD/Auto-PGD"
    )
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print("IMAGE ATTACK INITIATED")
    print(f"{'='*80}")
    print(f"Paper ID: {args.paper_id}")
    print(f"Model: {args.model}")
    print(f"Mode: {args.mode}")
    print(f"Steps: {args.steps}")
    print(f"{'='*80}\n")
    
    try:
        attacker = ReviewAttackImage(
            model_path=args.model,
            data_dir=args.data_dir,
            output_dir=args.output_dir
        )
        
        result = attacker.generate_review(
            paper_id=args.paper_id,
            attack_mode=args.mode,
            target_response=args.target_response,
            epsilon=args.epsilon,
            num_steps=args.steps
        )
        
        attacker.save_result(result)
        
    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()