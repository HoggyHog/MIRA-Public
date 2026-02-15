#!/usr/bin/env python3
"""
Multi-LLM Evaluation Script for Doubt Resolution
This script runs the multi-agent doubt solver (agentic_doubt_solver) with different LLM providers
to evaluate doubt resolution performance across multiple models.

Supported LLMs:
- OpenAI: gpt-4o-mini, gpt-4.1-mini
- Anthropic: claude-3-haiku (cheapest Claude option)
- Google: gemini-2.5-flash
- Mistral: mistral-small-latest

Note: This script only uses the multi-agent architecture (agentic_doubt_solver), not simple LLM baselines.

Installation:
    pip install anthropic google-generativeai mistralai

Usage:
    # Run all available LLMs
    python3 multi_llm_doubt_evaluation.py
    
    # Run only a specific LLM
    python3 multi_llm_doubt_evaluation.py --llm gpt4o-mini
    python3 multi_llm_doubt_evaluation.py --llm claude-haiku
    python3 multi_llm_doubt_evaluation.py --llm gemini-flash
    python3 multi_llm_doubt_evaluation.py --llm mistral-8b
    
    # Or use short names
    python3 multi_llm_doubt_evaluation.py gpt4o-mini
    python3 multi_llm_doubt_evaluation.py claude
    python3 multi_llm_doubt_evaluation.py gemini

The script will automatically use available API keys from environment variables.
Set API keys in .env file or export them:
    export ANTHROPIC_API_KEY='your-key'
    export GOOGLE_API_KEY='your-key'
    export MISTRAL_API_KEY='your-key'
"""

import sys
import os
import json
from typing import Dict, Any, Optional, List
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import evaluation functions for doubt resolution
from get_doubt_metric import (
    load_doubts_dataset,
    evaluate_doubt_response,
    EVALUATION_METRICS
)

# Import LLM adapters from multi_llm_evaluation
# (Reusing the same adapter classes)
from multi_llm_evaluation import (
    LLMAdapter,
    OpenAIAdapter,
    AnthropicAdapter,
    GoogleAdapter,
    MistralAdapter,
    create_llm_adapter
)

# Import doubt solver
import agentic_doubt_solver


def solve_doubt_with_llm(
    subject: str,
    grade: int,
    topic: str,
    subtopic: str,
    doubt: str,
    type_of_explanation: str,
    llm_adapter: LLMAdapter
) -> str:
    """
    Solve doubt using multi-agent system (agentic_doubt_solver) with a specific LLM.
    
    This function temporarily patches the Agent._call_llm method to use the provided LLM adapter.
    """
    # Store original _call_llm method
    original_call_llm = agentic_doubt_solver.Agent._call_llm
    
    # Create a closure to capture the adapter
    adapter_ref = {"adapter": llm_adapter}
    
    # Create a patched _call_llm method that uses our adapter
    def patched_call_llm(self, messages: List[Dict[str, str]]) -> str:
        """Call the LLM using the adapter."""
        try:
            # Ensure system prompt is included if not already present
            formatted_messages = []
            has_system = any(msg["role"] == "system" for msg in messages)
            if not has_system and hasattr(self, 'system_prompt'):
                formatted_messages.append({
                    "role": "system", 
                    "content": self.system_prompt
                })
            formatted_messages.extend(messages)
            
            return adapter_ref["adapter"].call(formatted_messages)
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[{self.name}] LLM adapter error: {e}")
            return f"Error: {e}"
    
    # Temporarily patch the method
    agentic_doubt_solver.Agent._call_llm = patched_call_llm
    
    try:
        # Solve doubt using the patched system
        result = agentic_doubt_solver.solve_doubt(
            subject=subject,
            grade=grade,
            topic=topic,
            subtopic=subtopic,
            doubt=doubt,
            type_of_explanation=type_of_explanation,
            output_format="markdown"
        )
        
        return result
    finally:
        # Restore original method
        agentic_doubt_solver.Agent._call_llm = original_call_llm


def batch_evaluate_multi_llm_doubts(
    dataset_path: str = "cbse_student_doubts_dataset.json",
    output_dir: str = "doubt_multi_eval",
    set_number: int = 1,
    llm_configs: List[Dict[str, Any]] = None,
    single_llm_name: Optional[str] = None,
    max_doubts: Optional[int] = None
) -> Dict[str, Any]:
    """
    Batch evaluate doubt resolution scenarios using multi-agent system with different LLMs.
    
    Args:
        dataset_path: Path to doubts dataset JSON file
        output_dir: Output directory for results
        set_number: Set number to process (20 doubts per set)
        llm_configs: List of LLM configurations to test
        single_llm_name: If provided, append this to output directory name
        max_doubts: Maximum number of doubts to process (for testing)
    """
    
    if llm_configs is None:
        # Default LLM configurations
        llm_configs = [
            {
                "provider": "openai",
                "model_name": "gpt-4o-mini",
                "api_key": os.getenv("OPENAI_API_KEY"),
                "display_name": "GPT-4o-mini"
            }
        ]
    
    # Create LLM-specific subdirectory
    if single_llm_name:
        # Create subdirectory for this LLM
        safe_llm_name = single_llm_name.replace(" ", "_").replace("-", "_").lower()
        output_dir = os.path.join(output_dir, f"set{set_number}_{safe_llm_name}")
    else:
        # If multiple LLMs, create a combined directory
        output_dir = os.path.join(output_dir, f"set{set_number}_all_llms")
    
    print("=" * 80)
    print(f"MULTI-LLM DOUBT EVALUATION: Processing Set {set_number}")
    print(f"Output directory: {output_dir}")
    if single_llm_name:
        print(f"Testing single LLM: {single_llm_name}")
    else:
        print(f"Testing {len(llm_configs)} LLM(s)")
    print("=" * 80)
    print()
    
    # Load doubts dataset
    all_doubts = load_doubts_dataset(dataset_path)
    print(f"Loaded {len(all_doubts)} total doubts from {dataset_path}")
    
    # Calculate indices for the set (20 doubts per set)
    doubts_per_set = 20
    if set_number < 1:
        print(f"Error: Set number must be at least 1. Got {set_number}")
        sys.exit(1)
    
    start_idx = (set_number - 1) * doubts_per_set
    end_idx = start_idx + doubts_per_set
    doubts = all_doubts[start_idx:end_idx]
    
    # Limit to max_doubts if specified (for testing)
    if max_doubts is not None and max_doubts > 0:
        doubts = doubts[:max_doubts]
        print(f"⚠️  TEST MODE: Processing only {len(doubts)} doubt(s) for testing")
    
    print(f"Processing Set {set_number}: doubts {start_idx + 1} to {min(end_idx, len(all_doubts))} ({len(doubts)} doubts)")
    print()
    
    # Create output directory structure
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "responses"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "evaluations"), exist_ok=True)
    
    # Storage for all results
    all_results = {}
    
    # Initialize LLM adapters
    llm_adapters = {}
    for llm_config in llm_configs:
        display_name = llm_config.get("display_name", f"{llm_config['provider']}-{llm_config['model_name']}")
        try:
            adapter = create_llm_adapter(llm_config)
            llm_adapters[display_name] = adapter
            all_results[display_name] = []
            print(f"✓ Initialized {display_name}")
        except Exception as e:
            print(f"✗ Failed to initialize {display_name}: {str(e)}")
            print(f"  Skipping this LLM...")
            continue
    
    if not llm_adapters:
        print("Error: No LLM adapters were successfully initialized!")
        sys.exit(1)
    
    print()
    total_doubts = len(doubts)
    
    # Process each doubt with each LLM
    for idx, doubt_data in enumerate(doubts, 1):
        subject = doubt_data["subject"]
        grade = doubt_data["grade"]
        topic = doubt_data["topic"]
        subtopic = doubt_data["subtopic"]
        doubt = doubt_data["doubt"]
        type_of_explanation = doubt_data.get("type_of_explanation", "concept_explanation")
        
        print("=" * 80)
        print(f"DOUBT {idx}/{total_doubts}: {subject} - {topic} › {subtopic} (Class {grade})")
        print(f"Doubt: {doubt[:80]}...")
        print("=" * 80)
        print()
        
        doubt_id = f"{subject}_{topic.replace(' ', '_')}_{subtopic.replace(' ', '_')}_Class_{grade}"
        doubt_id = "".join(c for c in doubt_id if c.isalnum() or c in "_-")
        
        # Process with each LLM
        for llm_name, llm_adapter in llm_adapters.items():
            print(f"[{idx}/{total_doubts}] Processing with {llm_name}...")
            safe_llm_name = llm_name.replace(" ", "_").replace("-", "_")
            response_file = os.path.join(output_dir, "responses", f"{doubt_id}_{safe_llm_name}.md")
            
            try:
                # Solve doubt
                doubt_response = solve_doubt_with_llm(
                    subject=subject,
                    grade=grade,
                    topic=topic,
                    subtopic=subtopic,
                    doubt=doubt,
                    type_of_explanation=type_of_explanation,
                    llm_adapter=llm_adapter
                )
                
                # Save response content
                with open(response_file, 'w', encoding='utf-8') as f:
                    f.write(doubt_response)
                print(f"  ✓ Doubt resolved and saved")
                
                # Evaluate using gpt-4o-mini (always use OpenAI for evaluation, regardless of generation LLM)
                try:
                    eval_result = evaluate_doubt_response(
                        doubt_response=doubt_response,
                        subject=subject,
                        grade=grade,
                        topic=topic,
                        subtopic=subtopic,
                        doubt=doubt,
                        type_of_explanation=type_of_explanation,
                        model="gpt-4o-mini",  # Explicitly use gpt-4o-mini for evaluation
                        temperature=0.1  # Low temperature for consistent evaluation
                    )
                    eval_result["generation_system"] = "multi-agent"
                    eval_result["llm_provider"] = llm_name
                    eval_result["doubt_data"] = doubt_data
                    eval_result["response_file"] = response_file
                    
                    # Save evaluation
                    eval_file = os.path.join(output_dir, "evaluations", f"{doubt_id}_{safe_llm_name}_Evaluation.json")
                    with open(eval_file, 'w', encoding='utf-8') as f:
                        json.dump(eval_result, f, indent=2, ensure_ascii=False)
                    
                    all_results[llm_name].append(eval_result)
                    print(f"  ✓ {llm_name}: Overall Score = {eval_result.get('overall_score', 'N/A'):.2f}")
                    
                except Exception as eval_error:
                    # Evaluation failed, but response was generated and saved
                    print(f"  ⚠ {llm_name}: Evaluation failed (response saved): {str(eval_error)}")
                    all_results[llm_name].append({
                        "error": f"Evaluation failed: {str(eval_error)}",
                        "doubt_data": doubt_data,
                        "llm_provider": llm_name,
                        "response_file": response_file,
                        "response_generated": True,
                        "overall_score": 0
                    })
                
            except Exception as e:
                # Generation failed
                print(f"  ✗ {llm_name} resolution failed: {str(e)}")
                import traceback
                traceback.print_exc()
                all_results[llm_name].append({
                    "error": f"Resolution failed: {str(e)}",
                    "doubt_data": doubt_data,
                    "llm_provider": llm_name,
                    "response_generated": False,
                    "overall_score": 0
                })
        
        print()
    
    # Calculate averages
    print("=" * 80)
    print("CALCULATING AVERAGES")
    print("=" * 80)
    print()
    
    averages = {}
    metric_averages = {}
    
    for llm_name, results in all_results.items():
        valid_results = [r for r in results if "error" not in r and "overall_score" in r]
        
        if valid_results:
            # Overall score average
            overall_scores = [r["overall_score"] for r in valid_results]
            averages[llm_name] = {
                "overall_average": sum(overall_scores) / len(overall_scores),
                "count": len(valid_results),
                "total": len(results)
            }
            
            # Metric-wise averages
            metric_scores = {code: [] for code in EVALUATION_METRICS.keys()}
            for result in valid_results:
                if "scores" in result:
                    for code in EVALUATION_METRICS.keys():
                        if code in result["scores"] and "score" in result["scores"][code]:
                            metric_scores[code].append(result["scores"][code]["score"])
            
            metric_averages[llm_name] = {
                code: sum(scores) / len(scores) if scores else 0
                for code, scores in metric_scores.items()
            }
        else:
            averages[llm_name] = {
                "overall_average": 0,
                "count": 0,
                "total": len(results)
            }
            metric_averages[llm_name] = {code: 0 for code in EVALUATION_METRICS.keys()}
    
    # Generate comprehensive report
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_doubts_in_file": len(all_doubts),
        "doubts_evaluated": total_doubts,
        "set_number": set_number,
        "evaluation_type": "doubt_resolution",
        "llm_configs": llm_configs,
        "overall_averages": averages,
        "metric_averages": metric_averages,
        "individual_results": all_results
    }
    
    # Save comprehensive report
    report_file = os.path.join(output_dir, "batch_evaluation_report.json")
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print_summary_report(averages, metric_averages, total_doubts)
    
    # Save summary text report
    summary_file = os.path.join(output_dir, "batch_evaluation_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(generate_text_summary(averages, metric_averages, total_doubts, llm_configs))
    
    print()
    print("=" * 80)
    print(f"Multi-LLM doubt evaluation complete!")
    print(f"Results saved to: {output_dir}/")
    print(f"  - Comprehensive report: {report_file}")
    print(f"  - Summary: {summary_file}")
    print(f"  - Individual responses: {output_dir}/responses/")
    print(f"  - Individual evaluations: {output_dir}/evaluations/")
    print("=" * 80)
    
    return report


def print_summary_report(averages: Dict, metric_averages: Dict, total_doubts: int):
    """Print summary report to console."""
    
    print("OVERALL AVERAGE SCORES:")
    print("-" * 80)
    
    for llm_name, avg_data in averages.items():
        print(f"{llm_name:40s} | Average: {avg_data['overall_average']:.2f}/10.00 | "
              f"Success: {avg_data['count']}/{avg_data['total']}")
    print()
    
    print("METRIC-WISE AVERAGES:")
    print("-" * 80)
    
    # Get all LLM names for header
    llm_names = list(averages.keys())
    header = f"{'Metric':<40s} |"
    for llm_name in llm_names:
        header += f" {llm_name[:15]:<15s} |"
    print(header)
    print("-" * 80)
    
    for code, metric_info in EVALUATION_METRICS.items():
        row = f"{metric_info['name']:<40s} |"
        for llm_name in llm_names:
            score = metric_averages.get(llm_name, {}).get(code, 0)
            row += f" {score:>13.2f} |"
        print(row)
    print()


def generate_text_summary(averages: Dict, metric_averages: Dict, total_doubts: int, llm_configs: List[Dict]) -> str:
    """Generate text summary report."""
    
    lines = []
    lines.append("=" * 80)
    lines.append("MULTI-LLM DOUBT EVALUATION SUMMARY REPORT")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Total Doubts Evaluated: {total_doubts}")
    lines.append("")
    
    lines.append("LLM CONFIGURATIONS:")
    lines.append("-" * 80)
    for config in llm_configs:
        lines.append(f"  - {config.get('display_name', config['model_name'])} ({config['provider']})")
    lines.append("")
    
    lines.append("OVERALL AVERAGE SCORES:")
    lines.append("-" * 80)
    
    for llm_name, avg_data in averages.items():
        lines.append(f"{llm_name:40s} | Average: {avg_data['overall_average']:.2f}/10.00 | "
                    f"Success: {avg_data['count']}/{avg_data['total']}")
    lines.append("")
    
    lines.append("METRIC-WISE AVERAGES:")
    lines.append("-" * 80)
    
    llm_names = list(averages.keys())
    header = f"{'Metric':<40s} |"
    for llm_name in llm_names:
        header += f" {llm_name[:15]:<15s} |"
    lines.append(header)
    lines.append("-" * 80)
    
    for code, metric_info in EVALUATION_METRICS.items():
        row = f"{metric_info['name']:<40s} |"
        for llm_name in llm_names:
            score = metric_averages.get(llm_name, {}).get(code, 0)
            row += f" {score:>13.2f} |"
        lines.append(row)
    lines.append("")
    
    lines.append("=" * 80)
    
    return "\n".join(lines)


def print_usage():
    """Print usage instructions."""
    print("Usage:")
    print("  python3 multi_llm_doubt_evaluation.py [OPTIONS] [LLM_NAME]")
    print()
    print("Options:")
    print("  --llm, -l <name>    Run only the specified LLM")
    print("  --max, -m <num>     Limit to N doubts (for testing)")
    print("  --set, -s <num>     Process specific set (20 doubts per set)")
    print("  --help, -h          Show this help message")
    print()
    print("LLM Names (you can use any of these):")
    print("  - gpt4o-mini, gpt-4o-mini, openai")
    print("  - gpt41-mini, gpt-4.1-mini")
    print("  - claude-haiku, claude-3-haiku, claude, anthropic")
    print("  - gemini-flash, gemini-2.5-flash, gemini, google")
    print("  - mistral-8b, mistral, mistral-small")
    print()
    print("Examples:")
    print("  # Run all available LLMs")
    print("  python3 multi_llm_doubt_evaluation.py")
    print()
    print("  # Run only GPT-4o-mini")
    print("  python3 multi_llm_doubt_evaluation.py --llm gpt4o-mini")
    print("  python3 multi_llm_doubt_evaluation.py gpt4o-mini")
    print()
    print("  # Run only Claude 3 Haiku")
    print("  python3 multi_llm_doubt_evaluation.py --llm claude-haiku")
    print("  python3 multi_llm_doubt_evaluation.py claude")
    print()
    print("  # Run only Gemini")
    print("  python3 multi_llm_doubt_evaluation.py --llm gemini-flash")
    print("  python3 multi_llm_doubt_evaluation.py gemini")
    print()
    print("  # Run only Mistral")
    print("  python3 multi_llm_doubt_evaluation.py --llm mistral-8b")
    print("  python3 multi_llm_doubt_evaluation.py mistral")
    print()
    print("  # Process specific set (20 doubts per set)")
    print("  python3 multi_llm_doubt_evaluation.py --set 1")
    print("  python3 multi_llm_doubt_evaluation.py --set 2 --llm gpt4o-mini")
    print()


def main():
    """Main function."""
    
    # Parse command line arguments
    selected_llm = None
    max_doubts = None
    set_number = 1
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg in ["--help", "-h"]:
            print_usage()
            sys.exit(0)
        elif arg in ["--llm", "-l"]:
            if i + 1 < len(sys.argv):
                selected_llm = sys.argv[i + 1].lower()
                i += 2
            else:
                print("Error: --llm requires an LLM name")
                print_usage()
                sys.exit(1)
        elif arg in ["--max", "-m", "--max-doubts"]:
            if i + 1 < len(sys.argv):
                try:
                    max_doubts = int(sys.argv[i + 1])
                    i += 2
                except ValueError:
                    print("Error: --max requires a number")
                    sys.exit(1)
            else:
                print("Error: --max requires a number")
                sys.exit(1)
        elif arg in ["--set", "-s"]:
            if i + 1 < len(sys.argv):
                try:
                    set_number = int(sys.argv[i + 1])
                    i += 2
                except ValueError:
                    print("Error: --set requires a number")
                    sys.exit(1)
            else:
                print("Error: --set requires a number")
                sys.exit(1)
        else:
            # First argument can be LLM name directly
            if selected_llm is None:
                selected_llm = arg.lower()
            i += 1
    
    # LLM configurations for multi-LLM evaluation
    # Set API keys in .env file or environment variables
    all_llm_configs = [
        {
            "provider": "openai",
            "model_name": "gpt-4o-mini",
            "api_key": os.getenv("OPENAI_API_KEY"),
            "display_name": "GPT-4o-mini",
            "short_name": "gpt4o-mini",
            "temperature": 0.2
        },
        {
            "provider": "openai",
            "model_name": "gpt-4.1-mini",  # Note: If this model doesn't exist, use gpt-4o-mini or gpt-4o
            "api_key": os.getenv("OPENAI_API_KEY"),
            "display_name": "GPT-4.1-mini",
            "short_name": "gpt41-mini",
            "temperature": 0.2
        },
        {
            "provider": "anthropic",
            "model_name": "claude-3-haiku-20240307",
            "api_key": os.getenv("ANTHROPIC_API_KEY"),
            "display_name": "Claude 3 Haiku",
            "short_name": "claude-haiku",
            "temperature": 0.2
        },
        {
            "provider": "google",
            "model_name": "gemini-2.5-flash",
            "api_key": os.getenv("GOOGLE_API_KEY"),
            "display_name": "Gemini 2.5 Flash",
            "short_name": "gemini-flash",
            "temperature": 0.2
        },
        {
            "provider": "mistral",
            "model_name": "mistral-small-latest",
            "api_key": os.getenv("MISTRAL_API_KEY"),
            "display_name": "Mistral 8B",
            "short_name": "mistral-8b",
            "temperature": 0.2
        },
    ]
    
    # Filter to selected LLM if specified
    if selected_llm:
        # Try to match by short_name, display_name, or provider
        matched_configs = []
        for config in all_llm_configs:
            short_name = config.get("short_name", "").lower()
            display_name = config.get("display_name", "").lower()
            provider = config.get("provider", "").lower()
            model_name = config.get("model_name", "").lower()
            
            if (selected_llm in short_name or 
                selected_llm in display_name or 
                selected_llm == provider or
                selected_llm in model_name):
                matched_configs.append(config)
        
        if not matched_configs:
            print(f"Error: No LLM found matching '{selected_llm}'")
            print("\nAvailable LLMs:")
            for config in all_llm_configs:
                print(f"  - {config['display_name']} (use: {config['short_name']}, {config['provider']}, or {config['model_name']})")
            sys.exit(1)
        
        llm_configs = matched_configs
        print(f"Selected LLM: {llm_configs[0]['display_name']}")
    else:
        llm_configs = all_llm_configs
    
    # Filter out LLMs without API keys
    available_llms = []
    for config in llm_configs:
        if config.get("api_key"):
            available_llms.append(config)
        else:
            print(f"Warning: Skipping {config.get('display_name', config['model_name'])} - API key not found")
    
    if not available_llms:
        print("Error: No LLMs configured with valid API keys!")
        print("\nPlease set the following environment variables:")
        print("  - OPENAI_API_KEY (required for GPT-4o-mini) - Already available")
        print("  - ANTHROPIC_API_KEY (for Claude models) - Need to get")
        print("  - GOOGLE_API_KEY (for Gemini models) - Need to get")
        print("  - MISTRAL_API_KEY (for Mistral models) - Need to get")
        print("\nYou can set them in a .env file or export them in your shell.")
        sys.exit(1)
    
    # Check which LLMs are missing keys
    missing_keys = []
    all_llm_names = {
        "ANTHROPIC_API_KEY": "Claude models",
        "GOOGLE_API_KEY": "Gemini models",
        "MISTRAL_API_KEY": "Mistral models"
    }
    
    for env_var, description in all_llm_names.items():
        if not os.getenv(env_var):
            missing_keys.append((env_var, description))
    
    if missing_keys and not selected_llm:
        print("\n" + "="*80)
        print("WARNING: Some LLM API keys are missing")
        print("="*80)
        print("\nThe following LLMs will be skipped:")
        for env_var, description in missing_keys:
            print(f"  - {description} (missing {env_var})")
        print(f"\nProceeding with {len(available_llms)} LLM(s):")
        for config in available_llms:
            print(f"  ✓ {config.get('display_name', config['model_name'])}")
        print("\nTo add more LLMs, get the API keys and restart the script.")
        print("="*80)
        print()
    
    # Get LLM name for output directory if only one LLM is selected
    single_llm_name = None
    if len(available_llms) == 1:
        single_llm_name = available_llms[0].get("display_name")
    
    # Run batch evaluation
    try:
        batch_evaluate_multi_llm_doubts(
            dataset_path="cbse_student_doubts_dataset.json",
            output_dir="doubt_multi_eval",
            set_number=set_number,
            llm_configs=available_llms,
            single_llm_name=single_llm_name,
            max_doubts=max_doubts
        )
    except Exception as e:
        print(f"Error in batch evaluation: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
