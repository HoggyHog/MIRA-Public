#!/usr/bin/env python3
"""
Multi-LLM Evaluation Script for Exam/Test Generation
This script runs the multi-agent architecture (QPA_2) with different LLM providers
to evaluate exam paper generation performance across multiple models.

Supported LLMs:
- OpenAI: gpt-4o-mini, gpt-4.1-mini
- Anthropic: claude-3-haiku (cheapest Claude option)
- Google: gemini-2.5-flash
- Mistral: mistral-8b (via API)

Note: This script only uses the multi-agent architecture (QPA_2), not simple LLM baselines.

Installation:
    pip install anthropic google-generativeai mistralai

Usage:
    # Run all available LLMs
    python3 multi_llm_evaluation.py
    
    # Run only a specific LLM
    python3 multi_llm_evaluation.py --llm gpt4o-mini
    python3 multi_llm_evaluation.py --llm claude-haiku
    python3 multi_llm_evaluation.py --llm gemini-flash
    python3 multi_llm_evaluation.py --llm mistral-8b
    
    # Or use short names
    python3 multi_llm_evaluation.py gpt4o-mini
    python3 multi_llm_evaluation.py claude
    python3 multi_llm_evaluation.py gemini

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

# Import evaluation functions for exam generation
from get_exam_metric import (
    load_scenarios,
    evaluate_exam,
    EVALUATION_METRICS
)

# LLM Provider Adapters
class LLMAdapter:
    """Base class for LLM adapters."""
    
    def __init__(self, model_name: str, api_key: str, temperature: float = 0.2, max_tokens: int = 4000):
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def call(self, messages: List[Dict[str, str]]) -> str:
        """Call the LLM API with messages. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement call method")


class OpenAIAdapter(LLMAdapter):
    """Adapter for OpenAI models."""
    
    def __init__(self, model_name: str, api_key: str, temperature: float = 0.2, max_tokens: int = 4000):
        super().__init__(model_name, api_key, temperature, max_tokens)
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
    
    def call(self, messages: List[Dict[str, str]]) -> str:
        """Call OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"OpenAI API error: {str(e)}")


class AnthropicAdapter(LLMAdapter):
    """Adapter for Anthropic Claude models."""
    
    def __init__(self, model_name: str, api_key: str, temperature: float = 0.2, max_tokens: int = 4000):
        super().__init__(model_name, api_key, temperature, max_tokens)
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
        except ImportError:
            raise ImportError("anthropic package not installed. Install with: pip install anthropic")
    
    def call(self, messages: List[Dict[str, str]]) -> str:
        """Call Anthropic API."""
        try:
            # Convert messages format for Anthropic
            system_message = None
            conversation_messages = []
            
            for msg in messages:
                if msg["role"] == "system":
                    system_message = msg["content"]
                else:
                    # Anthropic uses "user" and "assistant" roles
                    role = "user" if msg["role"] == "user" else "assistant"
                    conversation_messages.append({
                        "role": role,
                        "content": msg["content"]
                    })
            
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_message if system_message else "",
                messages=conversation_messages
            )
            
            # Extract text from response
            if response.content and len(response.content) > 0:
                return response.content[0].text
            return ""
        except Exception as e:
            raise Exception(f"Anthropic API error: {str(e)}")


class GoogleAdapter(LLMAdapter):
    """Adapter for Google Gemini models."""
    
    def __init__(self, model_name: str, api_key: str, temperature: float = 0.2, max_tokens: int = 4000):
        super().__init__(model_name, api_key, temperature, max_tokens)
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model_name)
        except ImportError:
            raise ImportError("google-generativeai package not installed. Install with: pip install google-generativeai")
    
    def call(self, messages: List[Dict[str, str]]) -> str:
        """Call Google Gemini API."""
        try:
            # Convert messages to a single prompt (matching test_gemini.py pattern)
            # Extract system message if present
            system_content = None
            user_messages = []
            
            for msg in messages:
                if msg["role"] == "system":
                    system_content = msg["content"]
                elif msg["role"] == "user":
                    user_messages.append(msg["content"])
                elif msg["role"] == "assistant":
                    # For assistant messages, we'll include them in context
                    user_messages.append(f"Assistant: {msg['content']}")
            
            # Build the prompt
            prompt_parts = []
            if system_content:
                prompt_parts.append(system_content)
            if user_messages:
                # Combine all user messages
                user_content = "\n\n".join(user_messages)
                prompt_parts.append(user_content)
            
            prompt = "\n\n".join(prompt_parts) if prompt_parts else ""
            
            # Configure generation (matching test_gemini.py pattern)
            generation_config = {
                "temperature": self.temperature,
                "max_output_tokens": self.max_tokens,
            }
            
            # Generate content (same pattern as test_gemini.py)
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            # Return text content
            return response.text
        except Exception as e:
            raise Exception(f"Google Gemini API error: {str(e)}")


class MistralAdapter(LLMAdapter):
    """Adapter for Mistral models."""
    
    def __init__(self, model_name: str, api_key: str, temperature: float = 0.2, max_tokens: int = 4000):
        super().__init__(model_name, api_key, temperature, max_tokens)
        try:
            from mistralai import Mistral
            self.client = Mistral(api_key=api_key)
        except ImportError:
            raise ImportError("mistralai package not installed. Install with: pip install mistralai")
    
    def call(self, messages: List[Dict[str, str]]) -> str:
        """Call Mistral API."""
        try:
            # Convert messages format for Mistral
            chat_messages = []
            for msg in messages:
                role = msg["role"]
                if role == "system":
                    # Mistral uses system messages
                    chat_messages.append({
                        "role": "system",
                        "content": msg["content"]
                    })
                else:
                    chat_messages.append({
                        "role": role,
                        "content": msg["content"]
                    })
            
            response = self.client.chat.complete(
                model=self.model_name,
                messages=chat_messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"Mistral API error: {str(e)}")


def create_llm_adapter(llm_config: Dict[str, Any]) -> LLMAdapter:
    """Create an LLM adapter based on configuration."""
    provider = llm_config["provider"]
    model_name = llm_config["model_name"]
    api_key = llm_config.get("api_key")
    temperature = llm_config.get("temperature", 0.2)
    max_tokens = llm_config.get("max_tokens", 4000)
    
    if not api_key:
        raise ValueError(f"API key not provided for {provider} {model_name}")
    
    if provider == "openai":
        return OpenAIAdapter(model_name, api_key, temperature, max_tokens)
    elif provider == "anthropic":
        return AnthropicAdapter(model_name, api_key, temperature, max_tokens)
    elif provider == "google":
        return GoogleAdapter(model_name, api_key, temperature, max_tokens)
    elif provider == "mistral":
        return MistralAdapter(model_name, api_key, temperature, max_tokens)
    else:
        raise ValueError(f"Unsupported provider: {provider}")


# Modified Agent class that uses LLM adapter
class MultiLLMAgent:
    """Agent that can use different LLM providers."""
    
    def __init__(self, llm_adapter: LLMAdapter, name: str = "BaseAgent"):
        self.llm_adapter = llm_adapter
        self.name = name
        self.system_prompt = "You are a helpful AI assistant."
    
    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """Call the LLM using the adapter."""
        # Ensure system prompt is included if not already present
        formatted_messages = []
        has_system = any(msg["role"] == "system" for msg in messages)
        if not has_system:
            formatted_messages.append({
                "role": "system", 
                "content": self.system_prompt
            })
        formatted_messages.extend(messages)
        
        return self.llm_adapter.call(formatted_messages)


# Import and monkey-patch the exam generation system
def generate_exam_with_llm(
    subject: str,
    sub_topic: str,
    grade: str,
    difficulty: str,
    question_types: List[str],
    duration: int,
    total_marks: int,
    special_remarks: str,
    llm_adapter: LLMAdapter
) -> str:
    """
    Generate exam using multi-agent system (QPA_2) with a specific LLM.
    
    This function temporarily patches the get_gpt4o_response function to use the provided LLM adapter.
    """
    # Import the exam generation system
    import QPA_2
    
    # Store original function
    original_get_gpt4o_response = QPA_2.get_gpt4o_response
    
    # Create a closure to capture the adapter
    adapter_ref = {"adapter": llm_adapter}
    
    # Create a patched get_gpt4o_response function that uses our adapter
    def patched_get_gpt4o_response(messages: List[Dict], temperature: float = 0.3) -> str:
        """Call the LLM using the adapter."""
        try:
            return adapter_ref["adapter"].call(messages)
        except Exception as e:
            print(f"Error calling LLM adapter: {e}")
            return ""
    
    # Temporarily patch the function
    QPA_2.get_gpt4o_response = patched_get_gpt4o_response
    
    try:
        # Generate exam using the patched system
        config = {
            "grade": grade,
            "subject": subject,
            "sub_topic": sub_topic,
            "difficulty": difficulty,
            "question_types": question_types,
            "duration": duration,
            "special_remarks": special_remarks,
            "total_marks": total_marks
        }
        
        result = QPA_2.generate_cbse_exam_paper(config)
        
        if result.get("success"):
            return result["paper_content"]
        else:
            raise Exception(f"Exam generation failed: {result.get('error', 'Unknown error')}")
    finally:
        # Restore original function
        QPA_2.get_gpt4o_response = original_get_gpt4o_response


def batch_evaluate_multi_llm(
    scenarios_file: str = "scenarios.json",
    output_dir: str = "exam_multi_eval",
    set_number: int = 2,
    llm_configs: List[Dict[str, Any]] = None,
    single_llm_name: Optional[str] = None,
    max_scenarios: Optional[int] = None
) -> Dict[str, Any]:
    """
    Batch evaluate exam generation scenarios using multi-agent system (QPA_2) with different LLMs.
    
    Args:
        scenarios_file: Path to scenarios JSON file
        output_dir: Output directory for results
        set_number: Set number to process (set 2 = items 31-60)
        llm_configs: List of LLM configurations to test
        single_llm_name: If provided, append this to output directory name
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
    print(f"MULTI-LLM EXAM EVALUATION: Processing Set {set_number} (items 31-60)")
    print(f"Output directory: {output_dir}")
    if single_llm_name:
        print(f"Testing single LLM: {single_llm_name}")
    else:
        print(f"Testing {len(llm_configs)} LLM(s)")
    print("=" * 80)
    print()
    
    # Load scenarios
    all_scenarios = load_scenarios(scenarios_file)
    print(f"Loaded {len(all_scenarios)} total scenarios from {scenarios_file}")
    
    # Calculate indices for set 2 (items 31-60)
    scenarios_per_set = 30
    if set_number < 1:
        print(f"Error: Set number must be at least 1. Got {set_number}")
        sys.exit(1)
    
    start_idx = (set_number - 1) * scenarios_per_set
    end_idx = start_idx + scenarios_per_set
    scenarios = all_scenarios[start_idx:end_idx]
    
    # Limit to max_scenarios if specified (for testing)
    if max_scenarios is not None and max_scenarios > 0:
        scenarios = scenarios[:max_scenarios]
        print(f"⚠️  TEST MODE: Processing only {len(scenarios)} scenario(s) for testing")
    
    print(f"Processing Set {set_number}: scenarios {start_idx + 1} to {min(end_idx, len(all_scenarios))} ({len(scenarios)} scenarios)")
    print()
    
    # Create output directory structure
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "exams"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "evaluations"), exist_ok=True)
    
    # Constant parameters for exam generation
    duration = 90
    total_marks = 80
    difficulty = "medium"
    question_types = ["mcq", "short_answer", "long_answer"]
    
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
    total_scenarios = len(scenarios)
    
    # Process each scenario with each LLM
    for idx, scenario in enumerate(scenarios, 1):
        class_level = scenario["class"]
        subject = scenario["subject"]
        chapter = scenario.get("chapter", "")
        topic = scenario["topic"]
        
        print("=" * 80)
        print(f"SCENARIO {idx}/{total_scenarios}: {subject} - {topic} (Class {class_level})")
        print("=" * 80)
        print()
        
        scenario_id = f"{subject}_{chapter}_{topic.replace(' ', '_')}_Class_{class_level}"
        scenario_id = "".join(c for c in scenario_id if c.isalnum() or c in "_-")
        
        # Process with each LLM
        for llm_name, llm_adapter in llm_adapters.items():
            print(f"[{idx}/{total_scenarios}] Processing with {llm_name}...")
            safe_llm_name = llm_name.replace(" ", "_").replace("-", "_")
            exam_file = os.path.join(output_dir, "exams", f"{scenario_id}_{safe_llm_name}.md")
            
            try:
                # Generate exam
                exam_content = generate_exam_with_llm(
                    subject=subject,
                    sub_topic=topic,
                    grade=class_level,
                    difficulty=difficulty,
                    question_types=question_types,
                    duration=duration,
                    total_marks=total_marks,
                    special_remarks=f"CBSE Class {class_level} curriculum, focus on {chapter}" if chapter else "",
                    llm_adapter=llm_adapter
                )
                
                # Save exam content
                with open(exam_file, 'w', encoding='utf-8') as f:
                    f.write(exam_content)
                print(f"  ✓ Exam generated and saved")
                
                # Evaluate using gpt-4o-mini (always use OpenAI for evaluation, regardless of generation LLM)
                try:
                    eval_result = evaluate_exam(
                        exam_content=exam_content,
                        subject=subject,
                        sub_topic=topic,
                        grade=class_level,
                        difficulty=difficulty,
                        question_types=question_types,
                        duration=duration,
                        total_marks=total_marks,
                        special_remarks=f"CBSE Class {class_level} curriculum, focus on {chapter}" if chapter else "",
                        model="gpt-4o-mini",  # Explicitly use gpt-4o-mini for evaluation
                        temperature=0.1  # Low temperature for consistent evaluation
                    )
                    eval_result["generation_system"] = "multi-agent"
                    eval_result["llm_provider"] = llm_name
                    eval_result["scenario"] = scenario
                    eval_result["exam_file"] = exam_file
                    
                    # Save evaluation
                    eval_file = os.path.join(output_dir, "evaluations", f"{scenario_id}_{safe_llm_name}_Evaluation.json")
                    with open(eval_file, 'w', encoding='utf-8') as f:
                        json.dump(eval_result, f, indent=2, ensure_ascii=False)
                    
                    all_results[llm_name].append(eval_result)
                    print(f"  ✓ {llm_name}: Overall Score = {eval_result.get('overall_score', 'N/A'):.2f}")
                    
                except Exception as eval_error:
                    # Evaluation failed, but exam was generated and saved
                    print(f"  ⚠ {llm_name}: Evaluation failed (exam saved): {str(eval_error)}")
                    all_results[llm_name].append({
                        "error": f"Evaluation failed: {str(eval_error)}",
                        "scenario": scenario,
                        "llm_provider": llm_name,
                        "exam_file": exam_file,
                        "exam_generated": True,
                        "overall_score": 0
                    })
                
            except Exception as e:
                # Generation failed
                print(f"  ✗ {llm_name} generation failed: {str(e)}")
                import traceback
                traceback.print_exc()
                all_results[llm_name].append({
                    "error": f"Generation failed: {str(e)}",
                    "scenario": scenario,
                    "llm_provider": llm_name,
                    "exam_generated": False,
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
        "total_scenarios_in_file": len(all_scenarios),
        "scenarios_evaluated": total_scenarios,
        "set_number": set_number,
        "evaluation_type": "exam_generation",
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
    print_summary_report(averages, metric_averages, total_scenarios)
    
    # Save summary text report
    summary_file = os.path.join(output_dir, "batch_evaluation_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(generate_text_summary(averages, metric_averages, total_scenarios, llm_configs))
    
    print()
    print("=" * 80)
    print(f"Multi-LLM exam evaluation complete!")
    print(f"Results saved to: {output_dir}/")
    print(f"  - Comprehensive report: {report_file}")
    print(f"  - Summary: {summary_file}")
    print(f"  - Individual exams: {output_dir}/exams/")
    print(f"  - Individual evaluations: {output_dir}/evaluations/")
    print("=" * 80)
    
    return report


def print_summary_report(averages: Dict, metric_averages: Dict, total_scenarios: int):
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


def generate_text_summary(averages: Dict, metric_averages: Dict, total_scenarios: int, llm_configs: List[Dict]) -> str:
    """Generate text summary report."""
    
    lines = []
    lines.append("=" * 80)
    lines.append("MULTI-LLM EXAM EVALUATION SUMMARY REPORT")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Total Scenarios Evaluated: {total_scenarios}")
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
    print("  python3 multi_llm_evaluation.py [OPTIONS] [LLM_NAME]")
    print()
    print("Options:")
    print("  --llm, -l <name>    Run only the specified LLM")
    print("  --max, -m <num>     Limit to N scenarios (for testing)")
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
    print("  python3 multi_llm_evaluation.py")
    print()
    print("  # Run only GPT-4o-mini")
    print("  python3 multi_llm_evaluation.py --llm gpt4o-mini")
    print("  python3 multi_llm_evaluation.py gpt4o-mini")
    print()
    print("  # Run only GPT-4.1-mini")
    print("  python3 multi_llm_evaluation.py --llm gpt41-mini")
    print("  python3 multi_llm_evaluation.py gpt-4.1-mini")
    print()
    print("  # Run only Claude 3 Haiku")
    print("  python3 multi_llm_evaluation.py --llm claude-haiku")
    print("  python3 multi_llm_evaluation.py claude")
    print()
    print("  # Run only Gemini")
    print("  python3 multi_llm_evaluation.py --llm gemini-flash")
    print("  python3 multi_llm_evaluation.py gemini")
    print()
    print("  # Run only Mistral")
    print("  python3 multi_llm_evaluation.py --llm mistral-8b")
    print("  python3 multi_llm_evaluation.py mistral")
    print()


def main():
    """Main function."""
    
    # Parse command line arguments
    selected_llm = None
    max_scenarios = None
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
        elif arg in ["--max", "-m", "--max-scenarios"]:
            if i + 1 < len(sys.argv):
                try:
                    max_scenarios = int(sys.argv[i + 1])
                    i += 2
                except ValueError:
                    print("Error: --max requires a number")
                    sys.exit(1)
            else:
                print("Error: --max requires a number")
                sys.exit(1)
        else:
            # First argument can be LLM name directly
            if selected_llm is None:
                selected_llm = arg.lower()
            i += 1
    
    # LLM configurations for multi-LLM evaluation
    # Set API keys in .env file or environment variables
    # 
    # Required API keys:
    # - OPENAI_API_KEY (for GPT-4o-mini) - Already available
    # - ANTHROPIC_API_KEY (for Claude models) - Need to get
    # - GOOGLE_API_KEY (for Gemini) - Need to get
    # - MISTRAL_API_KEY (for Mistral) - Need to get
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
            "model_name": "mistral-small-latest",  # Note: Mistral 8B might be "mistral-8b" or "mistral-small"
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
        print("\n" + "="*80)
        print("ACTION REQUIRED: Get API keys for Claude, Gemini, and Mistral")
        print("="*80)
        print("\n1. Anthropic Claude 3 Haiku (cheapest option):")
        print("   - Visit: https://console.anthropic.com/")
        print("   - Create account and get API key")
        print("   - Set: export ANTHROPIC_API_KEY='your-key'")
        print("   - Note: Using Claude 3 Haiku (cheapest Claude model)")
        print("\n2. Google Gemini:")
        print("   - Visit: https://makersuite.google.com/app/apikey")
        print("   - Create API key")
        print("   - Set: export GOOGLE_API_KEY='your-key'")
        print("\n3. Mistral:")
        print("   - Visit: https://console.mistral.ai/")
        print("   - Create account and get API key")
        print("   - Set: export MISTRAL_API_KEY='your-key'")
        print("\nAfter getting keys, the script will automatically detect them.")
        print("="*80)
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
        batch_evaluate_multi_llm(
            scenarios_file="scenarios.json",
            output_dir="exam_multi_eval",  # New folder structure
            set_number=2,  # Set 2 = items 31-60
            llm_configs=available_llms,
            single_llm_name=single_llm_name,
            max_scenarios=max_scenarios
        )
    except Exception as e:
        print(f"Error in batch evaluation: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
