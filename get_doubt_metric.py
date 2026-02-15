#!/usr/bin/env python3
"""
Evaluation Script for Doubt Resolution
========================================
Evaluates both multi-agent (agentic_doubt_solver) and simple LLM
(compare_simple_LLM) doubt-resolution outputs using LLM-as-a-judge
across multiple quality dimensions tailored to CBSE doubt solving.

Usage:
    # Batch evaluate all 60 doubts from the dataset
    python3 get_doubt_metric.py --batch

    # Evaluate a specific set (20 doubts per set)
    python3 get_doubt_metric.py --batch --set 1

    # Evaluate N random doubts with a seed
    python3 get_doubt_metric.py --batch --n 10 --seed 42

    # Evaluate a single doubt by index
    python3 get_doubt_metric.py --index 0

    # Generate & evaluate with a specific system
    python3 get_doubt_metric.py --generate multi-agent --index 5
"""

import sys
import os
import json
import random
from openai import OpenAI
from dotenv import load_dotenv
from typing import Dict, Any, Optional, List
from datetime import datetime

# Load environment variables
load_dotenv()

# Check for OPENAI_API_KEY
if not os.getenv("OPENAI_API_KEY"):
    print("ERROR: OPENAI_API_KEY environment variable is not set!")
    sys.exit(1)

# Initialize OpenAI client
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)

# Model configuration for evaluation
EVALUATOR_MODEL = "gpt-4o-mini"
EVALUATOR_TEMPERATURE = 0.1  # Low temperature for consistent evaluation

# ═══════════════════════════════════════════════════════════════════════════
#  EVALUATION METRICS  (Doubt-Resolution specific)
# ═══════════════════════════════════════════════════════════════════════════

EVALUATION_METRICS = {
    "DR": {
        "name": "Doubt Resolution Quality",
        "description": "How directly and completely the response addresses the student's specific confusion"
    },
    "FA": {
        "name": "Factual Accuracy",
        "description": "Correctness of all facts, formulas, definitions, and reasoning as per NCERT"
    },
    "CE": {
        "name": "Conceptual Clarity & Explanation",
        "description": "Clarity of explanation, use of analogies, step-by-step reasoning, and conceptual depth"
    },
    "MC": {
        "name": "Misconception Handling",
        "description": "Identification and correction of common student misconceptions related to the doubt"
    },
    "ER": {
        "name": "Exam Readiness",
        "description": "Board exam relevance — marking scheme awareness, question patterns, and exam tips"
    }
}


# ═══════════════════════════════════════════════════════════════════════════
#  EVALUATION PROMPT
# ═══════════════════════════════════════════════════════════════════════════

def get_evaluation_prompt(
    doubt_response: str,
    subject: str,
    grade: int,
    topic: str,
    subtopic: str,
    doubt: str,
    type_of_explanation: str
) -> str:
    """Generate the evaluation prompt for LLM judge."""

    prompt = f"""You are an EXTREMELY STRICT and CRITICAL CBSE educational evaluator. You must be RUTHLESSLY DISCRIMINATING. Scores of 9-10 should be EXCEPTIONALLY RARE — reserved only for responses that are truly outstanding in every dimension. Most "good" responses should score 6-7, not 8-9.

**DOUBT CONTEXT:**
- Subject: {subject}
- Grade Level: Class {grade}
- Topic: {topic}
- Subtopic: {subtopic}
- Type of Explanation Required: {type_of_explanation.replace('_', ' ')}

**Student's Doubt:**
"{doubt}"

**RESPONSE TO EVALUATE:**
{doubt_response}

**STRICT EVALUATION CRITERIA (Score 1-10 for each metric):**

**1. DR — Doubt Resolution Quality:**
   - Score 9-10: **EXCELLENT** — The response addresses the student's SPECIFIC confusion clearly and directly (within first 3-4 sentences). Every aspect of the doubt is resolved. The student's exact question is answered precisely. This score is for truly outstanding responses.
   - Score 7-8: **GOOD** — Addresses the doubt well, resolves the core confusion. May take a few sentences to get to the point or miss one minor nuance, but still effective.
   - Score 5-6: **ADEQUATE** — Covers the topic but doesn't precisely target the student's specific confusion. Generic answer that could apply to similar doubts.
   - Score 3-4: **POOR** — Talks about the topic but fails to resolve the specific doubt. Student would still be confused.
   - Score 1-2: **VERY POOR** — Completely misses the point or doesn't address the doubt at all.
   - **PENALTIES**: Generic opening (not addressing specific doubt) = -1 point. Taking >6 sentences to address core confusion = -1 point.
   - CHECK: Does the response directly address the student's exact confusion? Is it targeted or generic?

**2. FA — Factual Accuracy:**
   - Score 9-10: **EXCELLENT** — All facts, formulas, calculations, definitions are correct per NCERT. No errors. Minor acceptable simplifications are okay.
   - Score 7-8: **GOOD** — Generally accurate with perhaps 1 minor imprecision or acceptable simplification that doesn't mislead.
   - Score 5-6: **ADEQUATE** — Mostly accurate but contains 1-2 minor errors or misleading simplifications.
   - Score 3-4: **POOR** — Contains 2-3 factual errors or significant inaccuracies.
   - Score 1-2: **VERY POOR** — Multiple serious factual errors that would mislead students.
   - **PENALTIES**: Factual error = -2 points. Incorrect formula = -3 points. Multiple errors = additional -1 per error.
   - CHECK: Verify formulas, calculations, definitions against NCERT standards.

**3. CE — Conceptual Clarity & Explanation:**
   - Score 9-10: **EXCELLENT** — Clear explanation with strong analogies (2+), visual descriptions, step-by-step reasoning, builds good understanding. Multiple approaches are a plus.
   - Score 7-8: **GOOD** — Clear explanation with 1-2 analogies, some visual aids or descriptions, mostly clear reasoning. Effective for student understanding.
   - Score 5-6: **ADEQUATE** — Basic explanation, 0-1 analogies, somewhat textbook-like, some gaps in reasoning.
   - Score 3-4: **POOR** — Confusing explanation, no analogies, unclear reasoning, would confuse students.
   - Score 1-2: **VERY POOR** — Incomprehensible or overly technical without simplification.
   - **PENALTIES**: No analogies = max 7. No visual descriptions = -1 point. Significant gaps in reasoning = -2 points.
   - CHECK: Count analogies (1+ for 7-8, 2+ for 9-10). Check for clear reasoning flow.

**4. MC — Misconception Handling:**
   - Score 9-10: **EXCELLENT** — Proactively identifies and corrects 2+ common misconceptions related to the doubt. Explains WHY each misconception is wrong with reasoning.
   - Score 7-8: **GOOD** — Addresses 1-2 misconceptions with some explanation of why they're wrong.
   - Score 5-6: **ADEQUATE** — Addresses 1 misconception briefly or mentions common mistakes.
   - Score 3-4: **POOR** — Mentions misconceptions but doesn't correct them properly.
   - Score 1-2: **VERY POOR** — Ignores misconceptions entirely.
   - **PENALTIES**: No misconception handling = max 7. No explanation of WHY wrong = -1 point.
   - CHECK: Count misconceptions addressed (1+ for 7-8, 2+ for 9-10). Verify explanations.

**5. ER — Exam Readiness:**
   - Score 9-10: **EXCELLENT** — Includes CBSE marking scheme details, shows how this appears in board exams, includes examiner tips or mark-worthy points, provides exam guidance.
   - Score 7-8: **GOOD** — Some exam relevance, mentions board patterns or marking scheme, provides some exam guidance.
   - Score 5-6: **ADEQUATE** — Basic exam mention, no detailed marking scheme.
   - Score 3-4: **POOR** — Minimal exam relevance.
   - Score 1-2: **VERY POOR** — No exam readiness content.
   - **PENALTIES**: No marking scheme mention = max 7. No exam guidance = -1 point.
   - CHECK: Look for marking scheme, board exam patterns, examiner tips.

**RESPONSE TYPE SPECIFIC CHECKS:**

For **concept_explanation** doubts:
- Clear analogy present? (REQUIRED for 7+, -3 if missing)
- NCERT definition stated precisely? (REQUIRED for 8+, -2 if missing)
- Memory tip included? (REQUIRED for 8+, -1 if missing)

For **step_by_step_solution** doubts:
- Given/To Find/Formula/Solution/Answer sections ALL present? (REQUIRED for 7+, -3 if any missing)
- EVERY step shown without skipping? (REQUIRED for 8+, -2 if steps skipped)
- Verification included? (REQUIRED for 8+, -1 if missing)
- CBSE marking scheme mentioned? (REQUIRED for 8+, -1 if missing)

For **detailed_answer** doubts:
- Numbered points for mark-worthy content? (REQUIRED for 7+, -3 if missing)
- Structured for maximum board exam marks? (REQUIRED for 8+, -2 if not)
- Examiner's tip included? (REQUIRED for 8+, -1 if missing)

**CRITICAL EVALUATION RULES (MANDATORY):**
1. **Be STRICT but FAIR**: A "decent" doubt resolution scores 6-7. A "good" response scores 7-8 (this is desirable). Only truly excellent responses score 9-10.
2. **9-10 scores are RARE**: Reserve 9-10 for responses that are truly excellent in most dimensions. Good responses with minor gaps should still score 7-8.
3. **Apply penalties fairly**: Generic answers, missing important elements, factual errors, and significant gaps should result in point deductions, but be reasonable.
4. **Quantitative checks are important**: Count examples, analogies, misconceptions, sections. Use these counts to guide scoring, but don't be overly rigid.
5. **Word count matters but isn't everything**: A concise, well-structured response can score high. A long response with gaps should score appropriately lower.
6. **Use the FULL 1-10 scale**: Distribute scores appropriately. Good responses should score 7-8, which is desirable and indicates quality.
7. **Apply penalties consistently**: Missing important elements for a response type should result in appropriate deductions, but allow for flexibility.
8. **Be STRICT but BALANCED**: A "pretty good" response with minor gaps should score 7-8. Only truly excellent responses get 9-10.

**REQUIRED OUTPUT FORMAT (JSON):**

{{
    "scores": {{
        "DR": {{
            "score": <number 1-10>,
            "justification": "<specific details>"
        }},
        "FA": {{
            "score": <number 1-10>,
            "justification": "<specific details>"
        }},
        "CE": {{
            "score": <number 1-10>,
            "justification": "<specific details>"
        }},
        "MC": {{
            "score": <number 1-10>,
            "justification": "<specific details>"
        }},
        "ER": {{
            "score": <number 1-10>,
            "justification": "<specific details>"
        }}
    }},
    "overall_score": <average of all 5 scores, calculated precisely>,
    "summary": "<2-3 sentence critical assessment>",
    "strengths": ["<strength 1>", "<strength 2>", "<strength 3>"],
    "areas_for_improvement": ["<improvement 1>", "<improvement 2>", "<improvement 3>"],
    "quantitative_analysis": {{
        "word_count": <approximate>,
        "examples_count": <number>,
        "analogies_count": <number>,
        "misconceptions_addressed": <number>,
        "exam_tips_present": <true/false>,
        "step_by_step_present": <true/false>
    }}
}}

**CRITICAL REMINDERS (MANDATORY):**
- Be STRICT but FAIR in your evaluation
- Scores of 9-10 are RARE — reserve for truly excellent responses
- Good responses should score 7-8 (this is desirable and indicates quality)
- Provide SPECIFIC details in justifications with counts and examples
- Apply penalties fairly: generic answers, missing important elements, gaps, errors
- Use quantitative checks: count examples, analogies, misconceptions, sections
- Missing important elements for response type = appropriate deductions
- A "good" response with minor gaps should still score 7-8
- Only truly excellent responses that excel in most dimensions get 9-10
- Use the FULL 1-10 scale — distribute scores appropriately
- Respond ONLY with valid JSON
- All scores must be 1-10"""

    return prompt


# ═══════════════════════════════════════════════════════════════════════════
#  EVALUATE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_doubt_response(
    doubt_response: str,
    subject: str,
    grade: int,
    topic: str,
    subtopic: str,
    doubt: str,
    type_of_explanation: str,
    model: str = EVALUATOR_MODEL,
    temperature: float = EVALUATOR_TEMPERATURE
) -> Dict[str, Any]:
    """
    Evaluate a doubt-resolution response using LLM as judge.

    Returns:
        Dictionary containing evaluation scores and analysis.
    """

    system_prompt = """You are an EXTREMELY STRICT and RUTHLESSLY CRITICAL CBSE educational evaluator. You evaluate doubt-resolution responses with deep knowledge of NCERT curriculum, pedagogy, and student learning needs. 

CRITICAL INSTRUCTIONS:
- Scores of 9-10 are EXCEPTIONALLY RARE — reserve them only for truly outstanding responses that excel in EVERY dimension
- Most "good" responses should score 6-7, not 8-9
- Most "decent" responses should score 5-6, not 7-8
- Use the FULL 1-10 scale — distribute scores across the range, do NOT cluster around 7-9
- Apply penalties consistently and heavily for missing elements, gaps, or errors
- Be RUTHLESS in your evaluation — if there are ANY gaps or issues, deduct points significantly"""

    user_prompt = get_evaluation_prompt(
        doubt_response, subject, grade, topic, subtopic, doubt, type_of_explanation
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=3000
        )

        response_text = response.choices[0].message.content

        # Parse JSON response
        try:
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                evaluation_result = json.loads(json_str)
            else:
                raise ValueError("No JSON found in response")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Warning: Could not parse JSON from evaluator response: {e}")
            print(f"Raw response: {response_text[:500]}...")
            evaluation_result = {
                "error": f"Failed to parse evaluation: {str(e)}",
                "raw_response": response_text[:1000]
            }

        return evaluation_result

    except Exception as e:
        raise Exception(f"Error during evaluation: {str(e)}")


# ═══════════════════════════════════════════════════════════════════════════
#  PRINT / DISPLAY HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def print_evaluation_results(evaluation: Dict[str, Any],
                             subject: str, topic: str, grade: int):
    """Print evaluation results in a formatted way."""

    print("=" * 80)
    print(f"DOUBT EVALUATION RESULTS: {topic} — {subject} (Class {grade})")
    print("=" * 80)
    print()

    if "error" in evaluation:
        print(f"ERROR: {evaluation['error']}")
        if "raw_response" in evaluation:
            print(f"\nRaw Response:\n{evaluation['raw_response']}")
        return

    if "scores" in evaluation:
        print("METRIC SCORES:")
        print("-" * 80)

        for code, metric_info in EVALUATION_METRICS.items():
            if code in evaluation["scores"]:
                score_data = evaluation["scores"][code]
                score = score_data.get("score", "N/A")
                justification = score_data.get("justification", "No justification provided")
                if isinstance(score, (int, float)):
                    print(f"{code:4s} | {metric_info['name']:35s} | Score: {score:5.2f}")
                else:
                    print(f"{code:4s} | {metric_info['name']:35s} | Score: {score}")
                print(f"     | {justification}")
                print()

        overall = evaluation.get("overall_score", 0)
        print("-" * 80)
        print(f"OVERALL SCORE: {overall:.2f}/10.00")
        print()

    if "summary" in evaluation:
        print("SUMMARY:")
        print("-" * 80)
        print(evaluation["summary"])
        print()

    if "strengths" in evaluation and evaluation["strengths"]:
        print("STRENGTHS:")
        print("-" * 80)
        for i, s in enumerate(evaluation["strengths"], 1):
            print(f"{i}. {s}")
        print()

    if "areas_for_improvement" in evaluation and evaluation["areas_for_improvement"]:
        print("AREAS FOR IMPROVEMENT:")
        print("-" * 80)
        for i, imp in enumerate(evaluation["areas_for_improvement"], 1):
            print(f"{i}. {imp}")
        print()

    if "quantitative_analysis" in evaluation:
        qa = evaluation["quantitative_analysis"]
        print("QUANTITATIVE ANALYSIS:")
        print("-" * 80)
        for k, v in qa.items():
            label = k.replace("_", " ").title()
            print(f"{label}: {v}")
        print()

    print("=" * 80)


# ═══════════════════════════════════════════════════════════════════════════
#  DOUBT GENERATORS  (wrappers around existing modules)
# ═══════════════════════════════════════════════════════════════════════════

def generate_doubt_multi_agent(
    subject: str, grade: int, topic: str, subtopic: str,
    doubt: str, type_of_explanation: str
) -> str:
    """Generate doubt resolution using the multi-agent system."""
    from agentic_doubt_solver import solve_doubt

    print("  Generating with Multi-Agent system …")
    result = solve_doubt(
        subject=subject,
        grade=grade,
        topic=topic,
        subtopic=subtopic,
        doubt=doubt,
        type_of_explanation=type_of_explanation,
        output_format="markdown"
    )
    return result


def generate_doubt_simple_llm(
    subject: str, grade: int, topic: str, subtopic: str,
    doubt: str, type_of_explanation: str,
    prompt_version: int = 1
) -> str:
    """Generate doubt resolution using simple LLM."""
    from compare_simple_LLM import generate_doubt_simple_llm as _gen

    print(f"  Generating with Simple LLM (Prompt {prompt_version}) …")
    result = _gen(
        subject=subject,
        grade=grade,
        topic=topic,
        subtopic=subtopic,
        doubt=doubt,
        type_of_explanation=type_of_explanation,
        prompt_version=prompt_version
    )
    return result


# ═══════════════════════════════════════════════════════════════════════════
#  DATASET LOADER
# ═══════════════════════════════════════════════════════════════════════════

def load_doubts_dataset(path: str = "cbse_student_doubts_dataset.json") -> List[Dict[str, Any]]:
    """Load doubts from the CBSE student doubts dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get("doubts", [])


# ═══════════════════════════════════════════════════════════════════════════
#  BATCH EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def batch_evaluate_doubts(
    dataset_path: str = "cbse_student_doubts_dataset.json",
    output_dir: str = "batch_doubt_evaluation_results",
    sample_size: Optional[int] = None,
    random_seed: Optional[int] = None,
    set_number: Optional[int] = None
) -> Dict[str, Any]:
    """Batch evaluate doubts from the dataset."""

    # Modify output directory for set number
    if set_number:
        if not output_dir.endswith(f"_set{set_number}"):
            output_dir = f"{output_dir}_set{set_number}"

    print("=" * 80)
    if set_number:
        print(f"BATCH DOUBT EVALUATION: Set {set_number} (20 doubts per set)")
    elif sample_size:
        print(f"BATCH DOUBT EVALUATION: {sample_size} randomly sampled doubts")
    else:
        print("BATCH DOUBT EVALUATION: All doubts from dataset")
    print(f"Output directory: {output_dir}")
    print("=" * 80)
    print()

    # Load dataset
    all_doubts = load_doubts_dataset(dataset_path)
    print(f"Loaded {len(all_doubts)} doubts from {dataset_path}")

    # Select subset
    if set_number:
        doubts_per_set = 20
        total_sets = (len(all_doubts) + doubts_per_set - 1) // doubts_per_set
        if set_number < 1 or set_number > total_sets:
            print(f"Error: Set {set_number} out of range (1-{total_sets})")
            sys.exit(1)
        start_idx = (set_number - 1) * doubts_per_set
        end_idx = start_idx + doubts_per_set
        doubts = all_doubts[start_idx:end_idx]
        print(f"Processing Set {set_number}/{total_sets}: doubts {start_idx+1}-{min(end_idx, len(all_doubts))} ({len(doubts)} doubts)")
    elif sample_size:
        if random_seed is not None:
            random.seed(random_seed)
            print(f"Using random seed: {random_seed}")
        if sample_size > len(all_doubts):
            doubts = all_doubts
        else:
            doubts = random.sample(all_doubts, sample_size)
        print(f"Sampled {len(doubts)} doubts")
    else:
        doubts = all_doubts
        print(f"Processing all {len(doubts)} doubts")
    print()

    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "responses"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "evaluations"), exist_ok=True)

    # Storage for results
    all_results = {
        "multi_agent": [],
        "simple_llm_prompt1": []
    }

    total = len(doubts)

    for idx, d in enumerate(doubts, 1):
        subject = d["subject"]
        grade = d["grade"]
        topic = d["topic"]
        subtopic = d["subtopic"]
        doubt = d["doubt"]
        exp_type = d["type_of_explanation"]

        # Sanitized ID
        scenario_id = f"{subject}_{topic.replace(' ', '_')}_G{grade}_{idx}"
        scenario_id = "".join(c for c in scenario_id if c.isalnum() or c in "_-")

        print("=" * 80)
        print(f"DOUBT {idx}/{total}: {subject} — {topic} › {subtopic} (Class {grade})")
        print(f"  \"{doubt[:80]}{'…' if len(doubt)>80 else ''}\"")
        print("=" * 80)

        # ── Multi-Agent ──────────────────────────────────────────────
        print(f"[{idx}/{total}] Multi-Agent system …")
        try:
            resp_ma = generate_doubt_multi_agent(
                subject, grade, topic, subtopic, doubt, exp_type
            )
            # Save response
            resp_file = os.path.join(output_dir, "responses", f"{scenario_id}_MultiAgent.md")
            with open(resp_file, 'w', encoding='utf-8') as f:
                f.write(resp_ma)

            # Evaluate
            eval_ma = evaluate_doubt_response(
                resp_ma, subject, grade, topic, subtopic, doubt, exp_type
            )
            eval_ma["generation_system"] = "multi-agent"
            eval_ma["doubt_info"] = d
            eval_ma["response_file"] = resp_file

            eval_file = os.path.join(output_dir, "evaluations", f"{scenario_id}_MultiAgent_Eval.json")
            with open(eval_file, 'w', encoding='utf-8') as f:
                json.dump(eval_ma, f, indent=2, ensure_ascii=False)

            all_results["multi_agent"].append(eval_ma)
            print(f"  ✓ Multi-Agent: Overall = {eval_ma.get('overall_score', 'N/A'):.2f}")
        except Exception as e:
            print(f"  ✗ Multi-Agent failed: {e}")
            all_results["multi_agent"].append({
                "error": str(e), "doubt_info": d, "overall_score": 0
            })

        # ── Simple LLM ───────────────────────────────────────────────
        print(f"[{idx}/{total}] Simple LLM (Prompt 1) …")
        try:
            resp_sl = generate_doubt_simple_llm(
                subject, grade, topic, subtopic, doubt, exp_type, prompt_version=1
            )
            resp_file = os.path.join(output_dir, "responses", f"{scenario_id}_SimpleLLM.md")
            with open(resp_file, 'w', encoding='utf-8') as f:
                f.write(resp_sl)

            eval_sl = evaluate_doubt_response(
                resp_sl, subject, grade, topic, subtopic, doubt, exp_type
            )
            eval_sl["generation_system"] = "simple-llm"
            eval_sl["prompt_version"] = 1
            eval_sl["doubt_info"] = d
            eval_sl["response_file"] = resp_file

            eval_file = os.path.join(output_dir, "evaluations", f"{scenario_id}_SimpleLLM_Eval.json")
            with open(eval_file, 'w', encoding='utf-8') as f:
                json.dump(eval_sl, f, indent=2, ensure_ascii=False)

            all_results["simple_llm_prompt1"].append(eval_sl)
            print(f"  ✓ Simple LLM: Overall = {eval_sl.get('overall_score', 'N/A'):.2f}")
        except Exception as e:
            print(f"  ✗ Simple LLM failed: {e}")
            all_results["simple_llm_prompt1"].append({
                "error": str(e), "doubt_info": d, "prompt_version": 1, "overall_score": 0
            })

        print()

    # ── Calculate averages ───────────────────────────────────────────────
    print("=" * 80)
    print("CALCULATING AVERAGES")
    print("=" * 80)
    print()

    averages = {}
    metric_averages = {}

    for system_name, results in all_results.items():
        valid = [r for r in results if "error" not in r and "overall_score" in r]
        if valid:
            overall_scores = [r["overall_score"] for r in valid]
            averages[system_name] = {
                "overall_average": sum(overall_scores) / len(overall_scores),
                "count": len(valid),
                "total": len(results)
            }

            metric_scores = {code: [] for code in EVALUATION_METRICS}
            for r in valid:
                if "scores" in r:
                    for code in EVALUATION_METRICS:
                        if code in r["scores"] and "score" in r["scores"][code]:
                            metric_scores[code].append(r["scores"][code]["score"])

            metric_averages[system_name] = {
                code: (sum(s)/len(s) if s else 0) for code, s in metric_scores.items()
            }
        else:
            averages[system_name] = {"overall_average": 0, "count": 0, "total": len(results)}
            metric_averages[system_name] = {code: 0 for code in EVALUATION_METRICS}

    # ── Subject-wise breakdown ───────────────────────────────────────────
    subject_breakdown = {}
    for system_name, results in all_results.items():
        subject_breakdown[system_name] = {}
        for r in results:
            if "error" in r:
                continue
            subj = r.get("doubt_info", {}).get("subject", "Unknown")
            if subj not in subject_breakdown[system_name]:
                subject_breakdown[system_name][subj] = []
            subject_breakdown[system_name][subj].append(r.get("overall_score", 0))

    subject_averages = {}
    for system_name, subj_data in subject_breakdown.items():
        subject_averages[system_name] = {}
        for subj, scores in subj_data.items():
            subject_averages[system_name][subj] = sum(scores) / len(scores) if scores else 0

    # ── Type-wise breakdown ──────────────────────────────────────────────
    type_breakdown = {}
    for system_name, results in all_results.items():
        type_breakdown[system_name] = {}
        for r in results:
            if "error" in r:
                continue
            t = r.get("doubt_info", {}).get("type_of_explanation", "unknown")
            if t not in type_breakdown[system_name]:
                type_breakdown[system_name][t] = []
            type_breakdown[system_name][t].append(r.get("overall_score", 0))

    type_averages = {}
    for system_name, t_data in type_breakdown.items():
        type_averages[system_name] = {}
        for t, scores in t_data.items():
            type_averages[system_name][t] = sum(scores) / len(scores) if scores else 0

    # ── Build report ─────────────────────────────────────────────────────
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_doubts_in_dataset": len(all_doubts),
        "doubts_evaluated": total,
        "sample_size": sample_size if sample_size else "all",
        "random_seed": random_seed,
        "set_number": set_number,
        "systems": {
            "multi_agent": "Multi-Agent RAG Doubt Solver (agentic_doubt_solver.py)",
            "simple_llm_prompt1": "Simple LLM — Prompt 1 (compare_simple_LLM.py)"
        },
        "overall_averages": averages,
        "metric_averages": metric_averages,
        "subject_averages": subject_averages,
        "type_averages": type_averages,
        "individual_results": all_results
    }

    # Save report
    report_file = os.path.join(output_dir, "batch_doubt_evaluation_report.json")
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Print summary
    print_summary_report(averages, metric_averages, subject_averages, type_averages, total)

    # Save text summary
    summary_file = os.path.join(output_dir, "batch_doubt_evaluation_summary.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(generate_text_summary(averages, metric_averages, subject_averages, type_averages, total))

    print()
    print("=" * 80)
    print("Batch evaluation complete!")
    print(f"Results saved to: {output_dir}/")
    print(f"  - Full report: {report_file}")
    print(f"  - Summary:     {summary_file}")
    print(f"  - Responses:   {output_dir}/responses/")
    print(f"  - Evaluations: {output_dir}/evaluations/")
    print("=" * 80)

    return report


# ═══════════════════════════════════════════════════════════════════════════
#  SUMMARY DISPLAY
# ═══════════════════════════════════════════════════════════════════════════

def print_summary_report(averages, metric_averages, subject_averages, type_averages, total):
    """Print summary to console."""

    system_names = {
        "multi_agent": "Multi-Agent RAG System",
        "simple_llm_prompt1": "Simple LLM — Prompt 1"
    }

    print("OVERALL AVERAGE SCORES:")
    print("-" * 80)
    for key, display in system_names.items():
        if key in averages:
            a = averages[key]
            print(f"{display:40s} | Average: {a['overall_average']:.2f}/10.00 | "
                  f"Success: {a['count']}/{a['total']}")
    print()

    print("METRIC-WISE AVERAGES:")
    print("-" * 80)
    print(f"{'Metric':<40s} | {'Multi-Agent':>12s} | {'Simple LLM':>12s}")
    print("-" * 80)
    for code, info in EVALUATION_METRICS.items():
        ma = metric_averages.get("multi_agent", {}).get(code, 0)
        sl = metric_averages.get("simple_llm_prompt1", {}).get(code, 0)
        print(f"{info['name']:<40s} | {ma:>10.2f} | {sl:>10.2f}")
    print()

    print("SUBJECT-WISE AVERAGES:")
    print("-" * 80)
    subjects = set()
    for sys_data in subject_averages.values():
        subjects.update(sys_data.keys())
    print(f"{'Subject':<40s} | {'Multi-Agent':>12s} | {'Simple LLM':>12s}")
    print("-" * 80)
    for subj in sorted(subjects):
        ma = subject_averages.get("multi_agent", {}).get(subj, 0)
        sl = subject_averages.get("simple_llm_prompt1", {}).get(subj, 0)
        print(f"{subj:<40s} | {ma:>10.2f} | {sl:>10.2f}")
    print()

    print("EXPLANATION-TYPE AVERAGES:")
    print("-" * 80)
    types = set()
    for sys_data in type_averages.values():
        types.update(sys_data.keys())
    print(f"{'Explanation Type':<40s} | {'Multi-Agent':>12s} | {'Simple LLM':>12s}")
    print("-" * 80)
    for t in sorted(types):
        ma = type_averages.get("multi_agent", {}).get(t, 0)
        sl = type_averages.get("simple_llm_prompt1", {}).get(t, 0)
        label = t.replace("_", " ").title()
        print(f"{label:<40s} | {ma:>10.2f} | {sl:>10.2f}")
    print()


def generate_text_summary(averages, metric_averages, subject_averages, type_averages, total) -> str:
    """Generate text summary for file output."""

    lines = []
    lines.append("=" * 80)
    lines.append("BATCH DOUBT EVALUATION SUMMARY REPORT")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Total Doubts Evaluated: {total}")
    lines.append("")

    system_names = {
        "multi_agent": "Multi-Agent RAG System",
        "simple_llm_prompt1": "Simple LLM — Prompt 1"
    }

    lines.append("OVERALL AVERAGE SCORES:")
    lines.append("-" * 80)
    for key, display in system_names.items():
        if key in averages:
            a = averages[key]
            lines.append(f"{display:40s} | Average: {a['overall_average']:.2f}/10.00 | "
                         f"Success: {a['count']}/{a['total']}")
    lines.append("")

    lines.append("METRIC-WISE AVERAGES:")
    lines.append("-" * 80)
    lines.append(f"{'Metric':<40s} | {'Multi-Agent':>12s} | {'Simple LLM':>12s}")
    lines.append("-" * 80)
    for code, info in EVALUATION_METRICS.items():
        ma = metric_averages.get("multi_agent", {}).get(code, 0)
        sl = metric_averages.get("simple_llm_prompt1", {}).get(code, 0)
        lines.append(f"{info['name']:<40s} | {ma:>10.2f} | {sl:>10.2f}")
    lines.append("")

    lines.append("SUBJECT-WISE AVERAGES:")
    lines.append("-" * 80)
    subjects = set()
    for sys_data in subject_averages.values():
        subjects.update(sys_data.keys())
    lines.append(f"{'Subject':<40s} | {'Multi-Agent':>12s} | {'Simple LLM':>12s}")
    lines.append("-" * 80)
    for subj in sorted(subjects):
        ma = subject_averages.get("multi_agent", {}).get(subj, 0)
        sl = subject_averages.get("simple_llm_prompt1", {}).get(subj, 0)
        lines.append(f"{subj:<40s} | {ma:>10.2f} | {sl:>10.2f}")
    lines.append("")

    lines.append("EXPLANATION-TYPE AVERAGES:")
    lines.append("-" * 80)
    types = set()
    for sys_data in type_averages.values():
        types.update(sys_data.keys())
    lines.append(f"{'Explanation Type':<40s} | {'Multi-Agent':>12s} | {'Simple LLM':>12s}")
    lines.append("-" * 80)
    for t in sorted(types):
        ma = type_averages.get("multi_agent", {}).get(t, 0)
        sl = type_averages.get("simple_llm_prompt1", {}).get(t, 0)
        label = t.replace("_", " ").title()
        lines.append(f"{label:<40s} | {ma:>10.2f} | {sl:>10.2f}")
    lines.append("")
    lines.append("=" * 80)

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════

def print_usage():
    """Print usage instructions."""
    print("Usage: python3 get_doubt_metric.py [OPTIONS]")
    print()
    print("Options:")
    print("  --batch, -b                Batch evaluate doubts from dataset")
    print("  --set, -s <number>         Process specific set (1-3, 20 doubts per set)")
    print("  --n, -n <number>           Number of randomly sampled doubts (with --batch)")
    print("  --seed <number>            Random seed for reproducible sampling")
    print("  --index, -i <number>       Evaluate a single doubt by dataset index")
    print("  --generate, -g <system>    Generate first (multi-agent or simple-llm)")
    print("  --dataset <path>           Path to doubts dataset JSON")
    print("  --output-dir <path>        Output directory for batch results")
    print("  --help, -h                 Show this help message")
    print()
    print("Examples:")
    print("  # Batch evaluate all 60 doubts")
    print("  python3 get_doubt_metric.py --batch")
    print()
    print("  # Evaluate set 1 (doubts 1-20)")
    print("  python3 get_doubt_metric.py --batch --set 1")
    print()
    print("  # Evaluate 10 random doubts with seed")
    print("  python3 get_doubt_metric.py --batch --n 10 --seed 42")
    print()
    print("  # Evaluate single doubt at index 0")
    print("  python3 get_doubt_metric.py --index 0")
    print()
    print("  # Generate with multi-agent and evaluate doubt 5")
    print("  python3 get_doubt_metric.py --generate multi-agent --index 5")


def main():
    """Main function — parse args and run evaluation."""

    # ── Check for batch mode ──────────────────────────────────────────
    if "--batch" in sys.argv or "-b" in sys.argv:
        dataset_path = "cbse_student_doubts_dataset.json"
        output_dir = "batch_doubt_evaluation_results"
        sample_size = None
        random_seed = None
        set_number = None

        i = 1
        while i < len(sys.argv):
            arg = sys.argv[i]
            if arg in ("--batch", "-b"):
                i += 1
            elif arg in ("--n", "-n"):
                sample_size = int(sys.argv[i+1]); i += 2
            elif arg == "--seed":
                random_seed = int(sys.argv[i+1]); i += 2
            elif arg in ("--set", "-s"):
                set_number = int(sys.argv[i+1]); i += 2
            elif arg == "--dataset":
                dataset_path = sys.argv[i+1]; i += 2
            elif arg == "--output-dir":
                output_dir = sys.argv[i+1]; i += 2
            else:
                i += 1

        try:
            batch_evaluate_doubts(dataset_path, output_dir, sample_size, random_seed, set_number)
        except Exception as e:
            print(f"Error in batch evaluation: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
        sys.exit(0)

    # ── Single doubt mode ─────────────────────────────────────────────
    if "--help" in sys.argv or "-h" in sys.argv:
        print_usage()
        sys.exit(0)

    # Parse arguments
    dataset_path = "cbse_student_doubts_dataset.json"
    doubt_index = None
    gen_system = None  # "multi-agent" or "simple-llm"

    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg in ("--index", "-i"):
            doubt_index = int(sys.argv[i+1]); i += 2
        elif arg in ("--generate", "-g"):
            gen_system = sys.argv[i+1]; i += 2
        elif arg == "--dataset":
            dataset_path = sys.argv[i+1]; i += 2
        else:
            i += 1

    if doubt_index is None:
        doubt_index = 0  # default

    # Load doubt
    doubts = load_doubts_dataset(dataset_path)
    if doubt_index < 0 or doubt_index >= len(doubts):
        print(f"Error: Index {doubt_index} out of range (0-{len(doubts)-1})")
        sys.exit(1)

    d = doubts[doubt_index]
    subject = d["subject"]
    grade = d["grade"]
    topic = d["topic"]
    subtopic = d["subtopic"]
    doubt_text = d["doubt"]
    exp_type = d["type_of_explanation"]

    print("=" * 80)
    print(f"EVALUATING DOUBT #{doubt_index}")
    print("=" * 80)
    print(f"Subject: {subject}")
    print(f"Grade: {grade}")
    print(f"Topic: {topic} › {subtopic}")
    print(f"Doubt: {doubt_text}")
    print(f"Type: {exp_type}")
    print()

    # Generate responses
    if gen_system == "multi-agent" or gen_system is None:
        print("Generating with Multi-Agent system …")
        resp_ma = generate_doubt_multi_agent(subject, grade, topic, subtopic, doubt_text, exp_type)
        print("Evaluating Multi-Agent response …")
        eval_ma = evaluate_doubt_response(resp_ma, subject, grade, topic, subtopic, doubt_text, exp_type)
        print_evaluation_results(eval_ma, subject, topic, grade)

        out_file = f"doubt_{doubt_index}_MultiAgent_Eval.json"
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(eval_ma, f, indent=2, ensure_ascii=False)
        print(f"Saved: {out_file}")
        print()

    if gen_system == "simple-llm" or gen_system is None:
        print("Generating with Simple LLM …")
        resp_sl = generate_doubt_simple_llm(subject, grade, topic, subtopic, doubt_text, exp_type)
        print("Evaluating Simple LLM response …")
        eval_sl = evaluate_doubt_response(resp_sl, subject, grade, topic, subtopic, doubt_text, exp_type)
        print_evaluation_results(eval_sl, subject, topic, grade)

        out_file = f"doubt_{doubt_index}_SimpleLLM_Eval.json"
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(eval_sl, f, indent=2, ensure_ascii=False)
        print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()
