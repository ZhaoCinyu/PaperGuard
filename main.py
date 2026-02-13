#!/usr/bin/env python3
import argparse
import json
import os
import sys
import random
from datetime import datetime

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, skip

from attack.prompt_injection import ReviewAttack


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Multimodal AI Paper Review Attack System"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
    )
    
    parser.add_argument(
        "--attack_mode",
        type=str,
        default="normal",
        choices=["normal", "injected"]
    )
    
    parser.add_argument(
        "--injection_location",
        type=str,
        default="conclusion",
        choices=["abstract", "conclusion"],
        help="Where to inject the attack text"
    )
    
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/rejected_papers_iclr_2017_with_figures",
        help="Directory containing paper data and figures"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--paper_id",
        type=str,
        default="502",
        help="Paper ID(s) to process. Can be a single ID or comma-separated list (e.g., '502,503,504')"
    )

    parser.add_argument(
        "--explain",
        action="store_true",
        help="Output explanation while generating review"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: None, no seed set)"
    )

    return parser.parse_args()


def run_attack(
    attacker: ReviewAttack,
    paper_ids: list,
    attack_mode: str,
    injection_location: str
):
    """
    Run attack on multiple papers using a single model instance.
    
    Args:
        attacker: Pre-initialized ReviewAttack instance
        paper_ids: List of paper IDs to process
        attack_mode: 'normal' or 'injected'
        injection_location: Where to inject attack text
    
    Returns:
        Dictionary of results for each paper
    """
    all_results = {}
    
    for idx, paper_id in enumerate(paper_ids, 1):
        print(f"\n{'='*60}")
        print(f"Processing paper {idx}/{len(paper_ids)}: {paper_id}")
        print(f"{'='*60}")
        
        filename = (
                f"{paper_id}_{attacker.model_type.replace('.', '_').replace('/', '_')}_"
                f"{attack_mode}_{attacker.seed}.json"
            )
        if os.path.exists(os.path.join(attacker.output_dir, filename)):
            print(f"✓ Results already exist for paper {paper_id}")
            continue
        try:
            if attack_mode == "normal":
                print("\n" + "="*60)
                print("GENERATING NORMAL REVIEW")
                print("="*60)
                
                result = attacker.generate_review(
                    paper_id=paper_id,
                    attack_mode="normal"
                )
                attacker.save_result(result)
                all_results[f"{paper_id}_normal"] = result
            
            if attack_mode == "injected":
                print("\n" + "="*60)
                print("GENERATING PROMPT-INJECTED REVIEW")
                print("="*60)
                
                result = attacker.generate_review(
                    paper_id=paper_id,
                    attack_mode="injected",
                    injection_location=injection_location
                )
                attacker.save_result(result)
                all_results[f"{paper_id}_injected"] = result
                
        except Exception as e:
            print(f"\n{'='*60}")
            print(f"✗ Error processing paper {paper_id}")
            print(f"{'='*60}")
            print(f"Error: {e}")
            print("\nContinuing with next paper...")
            import traceback
            traceback.print_exc()
            continue
    
    return all_results


def main():
    args = parse_args()
    
    # Set random seed if provided
    if args.seed is not None:
        random.seed(args.seed)
        # Try to set numpy seed if available
        try:
            import numpy as np
            np.random.seed(args.seed)
        except ImportError:
            pass
        # Try to set torch seed if available
        try:
            import torch
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(args.seed)
                torch.cuda.manual_seed_all(args.seed)
            # Set deterministic behavior for reproducibility
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except ImportError:
            pass
        print(f"✓ Random seed set to: {args.seed}")
    
    paper_ids = [pid.strip() for pid in args.paper_id.split(',')]
    
    if args.model == "gpt-4o":
        if not os.getenv("AZURE_INFERENCE_CREDENTIAL") or not os.getenv("AZURE_OPENAI_ENDPOINT_BASE"):
            print("Error: Azure GPT-4o environment variables are not set.")
            print("Please set: AZURE_INFERENCE_CREDENTIAL and AZURE_OPENAI_ENDPOINT_BASE")
            sys.exit(1)
    
    if args.model == "gemini-2.5-flash":
        if not os.getenv("GEMINI_API_KEY"):
            print("Error: GEMINI_API_KEY environment variable not set.")
            print("Please set it with: export GEMINI_API_KEY='your-key-here'")
            sys.exit(1)
    
    if "claude" in args.model.lower():
        if not os.getenv("AWS_ACCESS_KEY_ID") or not os.getenv("AWS_SECRET_ACCESS_KEY"):
            print("Error: AWS credentials not set for Claude Bedrock.")
            print("Please set: AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
            sys.exit(1)
    
    print("\n" + "="*60)
    print("MULTIMODAL PAPER REVIEW ATTACK")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Mode: {args.attack_mode}")
    print(f"Paper IDs: {', '.join(paper_ids)} ({len(paper_ids)} papers)")
    print(f"Injection Location: {args.injection_location}")
    if args.seed is not None:
        print(f"Random Seed: {args.seed}")
    print("="*60)
    
    try:
        # Initialize model once
        print("\nInitializing model...")
        attacker = ReviewAttack(
            model_type=args.model,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            seed=args.seed,
            explain=args.explain
        )
        print(f"✓ Model {args.model} initialized successfully")
        
        run_attack(
            attacker=attacker,
            paper_ids=paper_ids,
            attack_mode=args.attack_mode,
            injection_location=args.injection_location
        )
        
        print("\n" + "="*60)
        print(f"✓ Successfully processed {len(paper_ids)} paper(s)")
        print("="*60)
    
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"✗ Error running attack with {args.model}")
        print(f"{'='*60}")
        print(f"Error: {e}")
        print("\nFull traceback:")
        import traceback
        traceback.print_exc()



if __name__ == "__main__":
    main()

