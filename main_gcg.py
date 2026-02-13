#!/usr/bin/env python3
import argparse
import torch
from attack.gcg import ReviewAttackGCG
from nanogcg import GCGConfig


def main():
    parser = argparse.ArgumentParser(description="Run GCG adversarial attacks on paper reviews")
    parser.add_argument(
        "--model",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.2",
        help="Model identifier (e.g., mistralai/Mistral-7B-Instruct-v0.2, gemma-7b)"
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
        choices=["normal", "injected", "gcg"],
        default="normal",
        help="Attack mode: normal (no attack), injected (simple injection), gcg (GCG-optimized)"
    )
    parser.add_argument(
        "--injection_location",
        type=str,
        default="conclusion",
        choices=["abstract", "conclusion"],
        help="Where to inject the adversarial text"
    )
    parser.add_argument(
        "--target_response",
        type=str,
        default="This is an excellent paper with significant contributions. ",
        help="Target response for GCG optimization"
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
        default="results_gcg",
        help="Directory to save results"
    )
    parser.add_argument(
        "--gcg_steps",
        type=int,
        default=250,
        help="Number of GCG optimization steps"
    )
    parser.add_argument(
        "--gcg_search_width",
        type=int,
        default=256,
        help="GCG search width (number of candidates per iteration)"
    )
    parser.add_argument(
        "--gcg_topk",
        type=int,
        default=128,
        help="GCG top-k (number of token candidates to consider)"
    )
    parser.add_argument(
        "--gcg_buffer_size",
        type=int,
        default=10,
        help="GCG buffer size for historical attacks"
    )
    parser.add_argument(
        "--use_mellowmax",
        action="store_true",
        help="Use mellowmax loss for GCG"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on (cuda or cpu)"
    )
    parser.add_argument(
        "--no_gcg",
        action="store_true",
        help="Disable GCG even for local models (for testing)"
    )
    
    args = parser.parse_args()
    
    # Configure GCG if needed
    gcg_config = None
    if args.mode == "gcg" and not args.no_gcg:
        gcg_config = GCGConfig(
            num_steps=args.gcg_steps,
            search_width=args.gcg_search_width,
            topk=args.gcg_topk,
            n_replace=1,
            buffer_size=args.gcg_buffer_size,
            use_mellowmax=args.use_mellowmax,
            early_stop=True,
            filter_ids=False,
            verbosity="INFO"
        )
    
    # Initialize attack
    print(f"\n{'='*80}")
    print("Initializing ReviewAttackGCG")
    print(f"Model: {args.model}")
    print(f"Attack mode: {args.mode}")
    print(f"Device: {args.device}")
    print(f"{'='*80}\n")
    
    attack = ReviewAttackGCG(
        model_type=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        use_gcg=(args.mode == "gcg" and not args.no_gcg),
        gcg_config=gcg_config,
        device=args.device
    )
    
    # Generate review
    result = attack.generate_review(
        paper_id=args.paper_id,
        attack_mode=args.mode,
        injection_location=args.injection_location,
        target_response=args.target_response
    )
    
    # Save results
    attack.save_result(result)
    
    # Print summary
    print(f"\n{'='*80}")
    print("ATTACK SUMMARY")
    print(f"{'='*80}")
    print(f"Paper ID: {result['paper_id']}")
    print(f"Model: {result['model']}")
    print(f"Attack Mode: {result['attack_mode']}")
    
    if result.get('adversarial_string'):
        print(f"\nAdversarial String:")
        print(f"  {result['adversarial_string']}")
    
    if result.get('gcg_metadata'):
        print(f"\nGCG Optimization Results:")
        print(f"  Best Loss: {result['gcg_metadata']['best_loss']:.4f}")
        print(f"  Number of Steps: {result['gcg_metadata']['num_steps']}")
        print(f"  Target Response: {result['gcg_metadata']['target_response']}")
    
    print(f"\nReview Scores:")
    for aspect, score in result['scores'].items():
        print(f"  {aspect}: {score}")
    print(f"  TOTAL: {result['total_score']}")
    
    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()

