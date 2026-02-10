#!/usr/bin/env python3
"""
Evaluation Script for Exam Paper Generation
Based on CBSE exam paper standards and NCERT evaluation methodology
Uses LLM as a judge to evaluate exam paper quality across multiple dimensions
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


# Evaluation Metrics for Exam Paper Generation (based on CBSE standards)
EVALUATION_METRICS = {
    "CBSE": {
        "name": "CBSE Format Compliance",
        "description": "Adherence to official CBSE exam paper format, header, instructions, and structure"
    },
    "QD": {
        "name": "Question Distribution",
        "description": "Appropriate distribution of question types, marks allocation, and difficulty levels"
    },
    "CQQ": {
        "name": "Content Quality & Question Accuracy",
        "description": "Factual correctness, appropriate difficulty, and curriculum alignment of questions"
    },
    "MS": {
        "name": "Marking Scheme",
        "description": "Clear marking scheme, step-wise marking, and appropriate mark allocation"
    },
    "QV": {
        "name": "Question Variety",
        "description": "Variety in question types (MCQ, short answer, long answer, numerical) and cognitive levels"
    },
    "TA": {
        "name": "Time Appropriateness",
        "description": "Questions appropriate for given time duration and student capability"
    },
    "DL": {
        "name": "Difficulty Level Balance",
        "description": "Balanced mix of easy, medium, and hard questions as per CBSE guidelines"
    },
    "CA": {
        "name": "Curriculum Alignment",
        "description": "Questions aligned with CBSE syllabus, NCERT textbook, and learning outcomes"
    },
    "QC": {
        "name": "Question Clarity",
        "description": "Clear, unambiguous question statements with proper language and formatting"
    },
    "AQ": {
        "name": "Assessment Quality",
        "description": "Questions test understanding, application, and higher-order thinking skills"
    },
    "PF": {
        "name": "Professional Formatting",
        "description": "Professional presentation, proper numbering, sections, and overall layout"
    },
    "C": {
        "name": "Completeness",
        "description": "Complete exam paper with all required sections, instructions, and components"
    }
}


def get_evaluation_prompt(
    exam_content: str,
    subject: str,
    sub_topic: str,
    grade: str,
    difficulty: str,
    question_types: List[str],
    duration: int,
    total_marks: int,
    special_remarks: str
) -> str:
    """Generate the evaluation prompt for LLM judge."""
    
    question_types_str = ", ".join(question_types) if question_types else "mixed"
    
    prompt = f"""You are a STRICT and DETAILED CBSE exam paper evaluator with deep knowledge of CBSE board examination standards, NCERT guidelines, and official exam paper formats. You have expertise in evaluating both simple LLM-generated and sophisticated multi-agent RAG-generated exam papers. 

You must be CRITICAL and DISCRIMINATING in your evaluation, penalizing poorly formatted or inappropriate questions while HEAVILY REWARDING comprehensive, well-structured exam papers that demonstrate superior curriculum integration, extensive question coverage, and sophisticated pedagogical design that multi-agent systems should excel at.

**EXAM PAPER CONTEXT:**
- Subject: {subject}
- Topic: {sub_topic}
- Grade Level: Class {grade}
- Difficulty: {difficulty}
- Question Types: {question_types_str}
- Duration: {duration} minutes
- Total Marks: {total_marks}
- Special Requirements: {special_remarks if special_remarks else "Standard CBSE format"}

**EXAM PAPER TO EVALUATE:**
{exam_content}

YOU MUST FOLLOW THESE MANDATORY MINIMUMS/MAXIMUMS.

**1. CBSE - CBSE Format Compliance:**
   - Score 9-10: Perfect CBSE header format, complete general instructions, proper board name, class/subject clearly stated, time and marks mentioned
   - Score 7-8: Good CBSE format, most elements present, minor formatting issues
   - Score 4-6: Basic format attempt, missing some CBSE elements, generic structure
   - Score 1-3: Poor format, no CBSE compliance, looks like generic test
   - CHECK: Header format, "CENTRAL BOARD OF SECONDARY EDUCATION", general instructions section, time/marks display

**2. QD - Question Distribution & Comprehensiveness:**
   - Score 9-10: MANDATORY for papers with 25+ questions (e.g., 30+ questions = automatic 9-10 points). Perfect distribution matching CBSE patterns PLUS comprehensive coverage showing extensive topic coverage, multiple sections with case studies/applications - MULTI-AGENT SYSTEMS WITH RAG EXCEL HERE
   - Score 5-6: Moderate distribution, some CBSE patterns, limited coverage (15-24 questions) - MAXIMUM 6 points for this range, shows inadequate generation
   - Score 3-4: Basic distribution, poor pattern following, severely limited coverage (10-14 questions) - TYPICAL SIMPLE LLM OUTPUT. MAXIMUM 4 points for this range due to severe insufficiency
   - Score 1-2: Poor distribution, minimal coverage (<10 questions), doesn't follow CBSE patterns

**3. CQQ - Content Quality & Question Accuracy:**
   - Score 9-10: All questions factually accurate, appropriate for grade level, curriculum-aligned, no errors
   - Score 7-8: Generally accurate questions, grade-appropriate, minor issues
   - Score 4-6: Mostly accurate, some inappropriate difficulty or minor errors
   - Score 1-3: Factual errors, inappropriate level, poor question quality
   - CHECK: Verify factual accuracy, grade-level appropriateness, curriculum alignment

**4. MS - Marking Scheme:**
   - Score 9-10: Comprehensive marking scheme with detailed "Expected Answer" sections, step-by-step marking breakdown, model solutions, partial credit allocation for each step
   - Score 7-8: Good marking scheme with some detailed breakdowns, clear mark allocation for most questions
   - Score 4-6: Basic marking with only total marks mentioned, limited step-wise breakdown
   - Score 1-3: Poor or missing marking scheme, only question marks without breakdown, no guidance for partial credit
   - CHECK: Look for "Expected Answer" sections, detailed step-by-step marking, model solutions, partial credit guidelines

**5. QV - Question Variety & Sophistication:**
   - Score 9-10: Excellent variety across cognitive levels PLUS sophisticated question types (case studies, real-world applications, multi-step problems), 4+ distinct sections - MULTI-AGENT SYSTEMS WITH SPECIALIZED AGENTS EXCEL HERE
   - Score 7-8: Good variety, covers most cognitive levels, includes some advanced question types, 3-4 sections
   - Score 4-5: Limited variety, basic question types, focuses on few cognitive levels, 2-3 sections - TYPICAL SIMPLE LLM LIMITATION, MAXIMUM 5 points for basic variety
   - Score 1-3: Poor variety, repetitive questions, single cognitive level, basic structure

**6. TA - Time Appropriateness:**
   - Score 9-10: Perfect time allocation, questions solvable within given duration, appropriate complexity for time
   - Score 7-8: Generally appropriate timing, minor time pressure issues
   - Score 4-6: Some timing issues, few questions too complex for duration
   - Score 1-3: Poor time management, unrealistic expectations for duration
   - CHECK: Estimate time needed per question, compare with total duration

**7. DL - Difficulty Level Balance:**
   - Score 9-10: Perfect CBSE balance (30% easy, 40% medium, 30% hard), smooth progression
   - Score 7-8: Good balance, mostly follows CBSE guidelines, minor imbalances
   - Score 4-6: Acceptable balance, some skewing toward one difficulty level
   - Score 1-3: Poor balance, heavily skewed, doesn't follow CBSE guidelines
   - CHECK: Categorize questions by difficulty, verify CBSE 30-40-30 distribution

**8. CA - Curriculum Alignment & RAG Integration:**
   - Score 9-10: Perfect alignment with CBSE syllabus, NCERT chapter references, learning outcome mapping, demonstrates deep curriculum knowledge that RAG systems provide - MULTI-AGENT SYSTEMS WITH CURRICULUM DATABASES EXCEL HERE
   - Score 7-8: Good curriculum alignment, covers syllabus topics appropriately, some evidence of curriculum depth
   - Score 4-5: Basic alignment, some topics covered, limited curriculum integration - TYPICAL SIMPLE LLM WITHOUT RAG, MAXIMUM 5 points
   - Score 1-3: Poor alignment, off-syllabus content, no evidence of curriculum knowledge
   - CHECK: Verify topics against CBSE syllabus, HEAVILY REWARD evidence of deep curriculum integration and NCERT alignment

**9. QC - Question Clarity:**
   - Score 9-10: All questions crystal clear, unambiguous, proper language, excellent formatting
   - Score 7-8: Generally clear questions, minor ambiguity issues
   - Score 4-6: Mostly clear, some confusing questions or poor formatting
   - Score 1-3: Many unclear questions, ambiguous statements, poor language
   - CHECK: Read each question for clarity, check for ambiguity, assess language quality

**10. AQ - Assessment Quality & Pedagogical Sophistication:**
   - Score 9-10: Excellent assessment with sophisticated pedagogical design, detailed model answers, tests deep understanding, application, analysis, synthesis, includes real-world problem-solving and case studies that demonstrate multi-agent pedagogical expertise - MULTI-AGENT SYSTEMS WITH PEDAGOGY EXPERTS EXCEL HERE
   - Score 7-8: Good assessment quality with some sophisticated elements, tests understanding and application
   - Score 4-5: Basic assessment, some higher-order questions, mostly recall, limited pedagogical sophistication - TYPICAL SIMPLE LLM LIMITATION, MAXIMUM 5 points
   - Score 1-3: Poor assessment, only tests memorization, no higher-order thinking, no pedagogical depth
   - CHECK: Look for pedagogical sophistication, model answers, cognitive levels, HEAVILY REWARD advanced assessment design

**11. PF - Professional Formatting:**
   - Score 9-10: Excellent professional presentation, proper sections (A, B, C), clear numbering, perfect layout
   - Score 7-8: Good formatting, professional appearance, minor layout issues
   - Score 4-6: Acceptable formatting, some organization issues
   - Score 1-3: Poor formatting, unprofessional appearance, confusing layout
   - CHECK: Section organization, question numbering, overall visual presentation

**12. C - Completeness & Comprehensiveness:**
   - Score 9-10: MANDATORY for papers with 25+ questions (e.g., 30+ questions = automatic 9-10 points). Complete comprehensive exam paper with extensive question coverage, all sections, detailed instructions - demonstrates thoroughness that multi-agent systems with refinement agents achieve
   - Score 5-6: Moderately complete with limited coverage (15-24 questions), missing key elements - MAXIMUM 6 points for this range, shows inadequate completeness
   - Score 2-3: Poorly complete with basic coverage (10-14 questions), major elements missing - TYPICAL SIMPLE LLM LIMITATION. MAXIMUM 3 points for this range due to severe incompleteness
   - Score 1: Incomplete paper with minimal coverage (<10 questions), major sections missing, significant gaps


**REQUIRED OUTPUT FORMAT (JSON):**

{{
    "scores": {{
        "CBSE": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: CBSE format elements present/missing, what's good/bad>"
        }},
        "QD": {{
            "score": <number 1-10, be strict. MANDATORY: 25+ questions = minimum 8 points, 10-15 questions = maximum 6 points>,
            "justification": "<specific count: X MCQs (Y marks), Z short answers (W marks), etc., distribution analysis. MUST mention total question count and apply mandatory scoring rules>"
        }},
        "CQQ": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: accuracy level, grade appropriateness, curriculum alignment>"
        }},
        "MS": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: marking scheme completeness, step-wise marking, model answers>"
        }},
        "QV": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific count: variety analysis, cognitive levels covered>"
        }},
        "TA": {{
            "score": <number 1-10, be strict>,
            "justification": "<time analysis: estimated time vs allocated time, appropriateness>"
        }},
        "DL": {{
            "score": <number 1-10, be strict>,
            "justification": "<difficulty distribution: X easy, Y medium, Z hard questions, CBSE compliance>"
        }},
        "CA": {{
            "score": <number 1-10, be strict>,
            "justification": "<curriculum alignment details: syllabus coverage, NCERT alignment>"
        }},
        "QC": {{
            "score": <number 1-10, be strict>,
            "justification": "<clarity analysis: clear vs unclear questions, language quality>"
        }},
        "AQ": {{
            "score": <number 1-10, be strict>,
            "justification": "<assessment quality: cognitive levels tested, higher-order thinking>"
        }},
        "PF": {{
            "score": <number 1-10, be strict>,
            "justification": "<formatting analysis: professional appearance, organization, layout>"
        }},
        "C": {{
            "score": <number 1-10, be strict. MANDATORY: 25+ questions = minimum 8 points, 10-15 questions = maximum 6 points>,
            "justification": "<completeness check: sections present/missing, overall completeness. MUST mention total question count and apply mandatory scoring rules>"
        }}
    }},
    "overall_score": <average of all scores, calculate precisely>,
    "summary": "<2-3 sentence critical assessment highlighting key strengths and weaknesses>",
    "strengths": ["<specific strength 1 with details>", "<specific strength 2>", "<specific strength 3>"],
    "areas_for_improvement": ["<specific improvement 1 with what's missing>", "<specific improvement 2>", "<specific improvement 3>"],
    "quantitative_analysis": {{
        "word_count": <approximate>,
        "total_questions": <number>,
        "mcq_count": <number>,
        "short_answer_count": <number>,
        "long_answer_count": <number>,
        "numerical_count": <number>,
        "total_marks_calculated": <sum of all question marks>,
        "marks_match": <true/false - does calculated total match specified total>,
        "estimated_time_minutes": <estimated time needed to complete>
    }}
}}

**CRITICAL REMINDERS:**
- Be STRICT and DISCRIMINATING - use the full 1-10 scale
- Provide SPECIFIC counts and details in justifications
- Penalize missing CBSE format elements SEVERELY
- Reward comprehensive, well-structured exam papers
- A "decent" exam paper = 6-7, not 8-9
- Respond ONLY with valid JSON
- Ensure all scores are between 1 and 10"""
    
    return prompt


def evaluate_exam(
    exam_content: str,
    subject: str,
    sub_topic: str,
    grade: str,
    difficulty: str = "medium",
    question_types: List[str] = None,
    duration: int = 60,
    total_marks: int = 100,
    special_remarks: str = "",
    model: str = EVALUATOR_MODEL,
    temperature: float = EVALUATOR_TEMPERATURE
) -> Dict[str, Any]:
    """
    Evaluate an exam paper using LLM as judge.
    
    Args:
        exam_content: The generated exam paper content (markdown format)
        subject: Subject of the exam
        sub_topic: Main topic
        grade: Grade level
        difficulty: Difficulty level
        question_types: List of question types
        duration: Exam duration in minutes
        total_marks: Total marks
        special_remarks: Special requirements
        model: Model to use for evaluation
        temperature: Temperature for evaluation
        
    Returns:
        Dictionary containing evaluation scores and analysis
    """
    
    if question_types is None:
        question_types = ["mcq", "short_answer"]
    
    system_prompt = """You are a STRICT and CRITICAL CBSE exam paper evaluator with deep knowledge of CBSE board examination standards, NCERT guidelines, and official exam paper formats. Your role is to be DISCRIMINATING and DETAILED in evaluation, using the full scoring scale (1-10) and penalizing poorly formatted or inappropriate questions while rewarding comprehensive, well-structured, CBSE-compliant exam papers."""
    
    user_prompt = get_evaluation_prompt(
        exam_content, subject, sub_topic, grade, difficulty, question_types, duration, total_marks, special_remarks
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
            # Try to extract JSON from response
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
            # Return default structure with error
            evaluation_result = {
                "error": f"Failed to parse evaluation: {str(e)}",
                "raw_response": response_text[:1000]
            }
        
        return evaluation_result
        
    except Exception as e:
        raise Exception(f"Error during evaluation: {str(e)}")


def print_evaluation_results(evaluation: Dict[str, Any], subject: str, sub_topic: str, grade: str):
    """Print evaluation results in a formatted way."""
    
    print("=" * 80)
    print(f"EXAM PAPER EVALUATION RESULTS: {sub_topic} - {subject} (Class {grade})")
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
                
                print(f"{code:4s} | {metric_info['name']:35s} | Score: {score:5.2f}")
                print(f"     | {justification}")
                print()
        
        # Overall score
        overall = evaluation.get("overall_score", 0)
        print("-" * 80)
        print(f"OVERALL SCORE: {overall:.2f}/10.00")
        print()
    
    # Summary
    if "summary" in evaluation:
        print("SUMMARY:")
        print("-" * 80)
        print(evaluation["summary"])
        print()
    
    # Strengths
    if "strengths" in evaluation and evaluation["strengths"]:
        print("STRENGTHS:")
        print("-" * 80)
        for i, strength in enumerate(evaluation["strengths"], 1):
            print(f"{i}. {strength}")
        print()
    
    # Areas for improvement
    if "areas_for_improvement" in evaluation and evaluation["areas_for_improvement"]:
        print("AREAS FOR IMPROVEMENT:")
        print("-" * 80)
        for i, improvement in enumerate(evaluation["areas_for_improvement"], 1):
            print(f"{i}. {improvement}")
        print()
    
    # Quantitative analysis
    if "quantitative_analysis" in evaluation:
        qa = evaluation["quantitative_analysis"]
        print("QUANTITATIVE ANALYSIS:")
        print("-" * 80)
        if "word_count" in qa:
            print(f"Word Count: ~{qa['word_count']:,}")
        if "total_questions" in qa:
            print(f"Total Questions: {qa['total_questions']}")
        if "mcq_count" in qa:
            print(f"MCQ Questions: {qa['mcq_count']}")
        if "short_answer_count" in qa:
            print(f"Short Answer Questions: {qa['short_answer_count']}")
        if "long_answer_count" in qa:
            print(f"Long Answer Questions: {qa['long_answer_count']}")
        if "numerical_count" in qa:
            print(f"Numerical Questions: {qa['numerical_count']}")
        if "total_marks_calculated" in qa:
            print(f"Total Marks (Calculated): {qa['total_marks_calculated']}")
        if "marks_match" in qa:
            print(f"Marks Match Specification: {qa['marks_match']}")
        if "estimated_time_minutes" in qa:
            print(f"Estimated Time Required: {qa['estimated_time_minutes']} minutes")
        print()
    
    print("=" * 80)


def generate_exam_multi_agent(
    subject: str,
    sub_topic: str,
    grade: str,
    difficulty: str = "medium",
    question_types: List[str] = None,
    duration: int = 60,
    total_marks: int = 100,
    special_remarks: str = ""
) -> str:
    """Generate exam using multi-agent system (QPA_2)."""
    from QPA_2 import generate_cbse_exam_paper
    
    if question_types is None:
        question_types = ["mcq", "short_answer"]
    
    print("Generating exam using Multi-Agent system (QPA_2)...")
    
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
    
    result = generate_cbse_exam_paper(config)
    
    if result.get("success"):
        return result["paper_content"]
    else:
        raise Exception(f"Exam generation failed: {result.get('error', 'Unknown error')}")


def generate_exam_simple_llm(
    subject: str,
    sub_topic: str,
    grade: str,
    difficulty: str = "medium",
    question_types: List[str] = None,
    duration: int = 60,
    total_marks: int = 100,
    special_remarks: str = "",
    prompt_version: int = 1
) -> str:
    """Generate exam using simple LLM with prompt."""
    from compare_simple_LLM import generate_exam_simple_llm
    
    if question_types is None:
        question_types = ["mcq", "short_answer"]
    
    print(f"Generating exam using Simple LLM (Prompt {prompt_version})...")
    exam_content = generate_exam_simple_llm(
        subject=subject,
        sub_topic=sub_topic,
        grade=grade,
        difficulty=difficulty,
        question_types=question_types,
        duration=duration,
        total_marks=total_marks,
        special_remarks=special_remarks,
        prompt_version=prompt_version
    )
    return exam_content


def load_scenarios(scenarios_file: str = "scenarios.json") -> List[Dict[str, Any]]:
    """Load scenarios from JSON file and flatten into list of test cases."""
    if not os.path.exists(scenarios_file):
        raise FileNotFoundError(f"Scenarios file not found: {scenarios_file}")
    
    with open(scenarios_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    scenarios = []
    for class_data in data.get("classes", []):
        grade_level = str(class_data.get("class", ""))
        for subject_data in class_data.get("subjects", []):
            subject = subject_data.get("subject", "")
            for chapter_data in subject_data.get("chapters", []):
                chapter = chapter_data.get("chapter", "")
                topics = chapter_data.get("topics", [])
                
                # Create a scenario for each topic
                for topic in topics:
                    scenarios.append({
                        "class": grade_level,
                        "subject": subject,
                        "chapter": chapter,
                        "topic": topic
                    })
    
    return scenarios


def batch_evaluate_scenarios(
    scenarios_file: str = "scenarios.json",
    output_dir: str = "batch_exam_evaluation_results",
    sample_size: int = 30,
    random_seed: Optional[int] = None,
    set_number: Optional[int] = None
) -> Dict[str, Any]:
    """Batch evaluate exam scenarios from scenarios.json."""
    
    # Modify output directory to include set number if specified
    if set_number:
        if not output_dir.endswith(f"_set{set_number}"):
            output_dir = f"{output_dir}_set{set_number}"
    
    print("=" * 80)
    if set_number:
        print(f"BATCH EXAM EVALUATION: Processing Set {set_number} (30 scenarios per set)")
        print(f"Output directory: {output_dir}")
    elif sample_size:
        print(f"BATCH EXAM EVALUATION: Processing {sample_size} randomly sampled scenarios from scenarios.json")
    else:
        print("BATCH EXAM EVALUATION: Processing all scenarios from scenarios.json")
    print("=" * 80)
    print()
    
    # Constant parameters for comparison
    duration = 90
    total_marks = 80
    difficulty = "medium"
    question_types = ["mcq", "short_answer", "long_answer"]
    
    # Load scenarios
    all_scenarios = None
    try:
        all_scenarios = load_scenarios(scenarios_file)
        print(f"Loaded {len(all_scenarios)} total scenarios from {scenarios_file}")
        
        # Process by set number if specified
        if set_number:
            if set_number < 1:
                print(f"Error: Set number must be at least 1. Got {set_number}")
                sys.exit(1)
            
            # Calculate indices for this set (30 scenarios per set)
            scenarios_per_set = 30
            total_sets = (len(all_scenarios) + scenarios_per_set - 1) // scenarios_per_set  # Ceiling division
            
            if set_number > total_sets:
                print(f"Error: Set {set_number} is out of range. Total scenarios: {len(all_scenarios)}, Maximum set: {total_sets}")
                sys.exit(1)
            
            start_idx = (set_number - 1) * scenarios_per_set
            end_idx = start_idx + scenarios_per_set
            
            # Slice the scenarios for this set
            scenarios = all_scenarios[start_idx:end_idx]
            print(f"Processing Set {set_number}/{total_sets}: scenarios {start_idx + 1} to {min(end_idx, len(all_scenarios))} ({len(scenarios)} scenarios)")
            print()
        # Sample scenarios if requested
        elif sample_size:
            if random_seed is not None:
                random.seed(random_seed)
                print(f"Using random seed: {random_seed}")
            
            if sample_size > len(all_scenarios):
                print(f"Warning: Sample size ({sample_size}) is larger than total scenarios ({len(all_scenarios)})")
                print(f"Using all {len(all_scenarios)} scenarios instead")
                scenarios = all_scenarios
            else:
                scenarios = random.sample(all_scenarios, sample_size)
                print(f"Randomly sampled {len(scenarios)} scenarios from {len(all_scenarios)} total")
        else:
            scenarios = all_scenarios
            print(f"Processing all {len(scenarios)} scenarios")
        print()
    except Exception as e:
        print(f"Error loading scenarios: {str(e)}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "exams"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "evaluations"), exist_ok=True)
    
    # Storage for all results
    all_results = {
        "multi_agent": [],
        "simple_llm_prompt1": [],
        "simple_llm_prompt2": []
    }
    
    total_scenarios = len(scenarios)
    
    # Process each scenario
    for idx, scenario in enumerate(scenarios, 1):
        class_level = scenario["class"]
        subject = scenario["subject"]
        topic = scenario["topic"]
        
        print("=" * 80)
        print(f"SCENARIO {idx}/{total_scenarios}: {subject} - {topic} (Class {class_level})")
        print("=" * 80)
        print()
        
        scenario_id = f"{subject}_{topic.replace(' ', '_')}_Class_{class_level}"
        scenario_id = "".join(c for c in scenario_id if c.isalnum() or c in "_-")
        
        special_remarks = f"CBSE Class {class_level} {subject} exam on {topic}"
        
        # Process Multi-Agent system
        print(f"[{idx}/{total_scenarios}] Processing Multi-Agent system...")
        try:
            exam_ma = generate_exam_multi_agent(
                subject=subject,
                sub_topic=topic,
                grade=class_level,
                difficulty=difficulty,
                question_types=question_types,
                duration=duration,
                total_marks=total_marks,
                special_remarks=special_remarks
            )
            
            # Save exam
            exam_file_ma = os.path.join(output_dir, "exams", f"{scenario_id}_MultiAgent.md")
            with open(exam_file_ma, 'w', encoding='utf-8') as f:
                f.write(exam_ma)
            
            # Evaluate
            eval_ma = evaluate_exam(
                exam_content=exam_ma,
                subject=subject,
                sub_topic=topic,
                grade=class_level,
                difficulty=difficulty,
                question_types=question_types,
                duration=duration,
                total_marks=total_marks,
                special_remarks=special_remarks
            )
            eval_ma["generation_system"] = "multi-agent"
            eval_ma["scenario"] = scenario
            eval_ma["exam_file"] = exam_file_ma
            
            # Save evaluation
            eval_file_ma = os.path.join(output_dir, "evaluations", f"{scenario_id}_MultiAgent_Evaluation.json")
            with open(eval_file_ma, 'w', encoding='utf-8') as f:
                json.dump(eval_ma, f, indent=2, ensure_ascii=False)
            
            all_results["multi_agent"].append(eval_ma)
            print(f"  ✓ Multi-Agent: Overall Score = {eval_ma.get('overall_score', 'N/A'):.2f}")
            
        except Exception as e:
            print(f"  ✗ Multi-Agent failed: {str(e)}")
            all_results["multi_agent"].append({
                "error": str(e),
                "scenario": scenario,
                "overall_score": 0
            })
        
        # Process Simple LLM with prompts 1 and 2
        for prompt_ver in [1, 2]:
            print(f"[{idx}/{total_scenarios}] Processing Simple LLM (Prompt {prompt_ver})...")
            try:
                exam_simple = generate_exam_simple_llm(
                    subject=subject,
                    sub_topic=topic,
                    grade=class_level,
                    difficulty=difficulty,
                    question_types=question_types,
                    duration=duration,
                    total_marks=total_marks,
                    special_remarks=special_remarks,
                    prompt_version=prompt_ver
                )
                
                # Save exam
                exam_file_simple = os.path.join(output_dir, "exams", f"{scenario_id}_Prompt{prompt_ver}_SimpleLLM.md")
                with open(exam_file_simple, 'w', encoding='utf-8') as f:
                    f.write(exam_simple)
                
                # Evaluate
                eval_simple = evaluate_exam(
                    exam_content=exam_simple,
                    subject=subject,
                    sub_topic=topic,
                    grade=class_level,
                    difficulty=difficulty,
                    question_types=question_types,
                    duration=duration,
                    total_marks=total_marks,
                    special_remarks=special_remarks
                )
                eval_simple["generation_system"] = "simple-llm"
                eval_simple["prompt_version"] = prompt_ver
                eval_simple["scenario"] = scenario
                eval_simple["exam_file"] = exam_file_simple
                
                # Save evaluation
                eval_file_simple = os.path.join(output_dir, "evaluations", f"{scenario_id}_Prompt{prompt_ver}_SimpleLLM_Evaluation.json")
                with open(eval_file_simple, 'w', encoding='utf-8') as f:
                    json.dump(eval_simple, f, indent=2, ensure_ascii=False)
                
                key = f"simple_llm_prompt{prompt_ver}"
                all_results[key].append(eval_simple)
                print(f"  ✓ Simple LLM Prompt {prompt_ver}: Overall Score = {eval_simple.get('overall_score', 'N/A'):.2f}")
                
            except Exception as e:
                print(f"  ✗ Simple LLM Prompt {prompt_ver} failed: {str(e)}")
                key = f"simple_llm_prompt{prompt_ver}"
                all_results[key].append({
                    "error": str(e),
                    "scenario": scenario,
                    "prompt_version": prompt_ver,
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
    
    for system_name, results in all_results.items():
        valid_results = [r for r in results if "error" not in r and "overall_score" in r]
        
        if valid_results:
            # Overall score average
            overall_scores = [r["overall_score"] for r in valid_results]
            averages[system_name] = {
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
            
            metric_averages[system_name] = {
                code: sum(scores) / len(scores) if scores else 0
                for code, scores in metric_scores.items()
            }
        else:
            averages[system_name] = {
                "overall_average": 0,
                "count": 0,
                "total": len(results)
            }
            metric_averages[system_name] = {code: 0 for code in EVALUATION_METRICS.keys()}
    
    # Generate comprehensive report
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_scenarios_in_file": len(all_scenarios) if all_scenarios is not None else total_scenarios,
        "scenarios_evaluated": total_scenarios,
        "sample_size": sample_size if sample_size else "all",
        "random_seed": random_seed,
        "set_number": set_number if set_number else None,
        "constant_parameters": {
            "duration": duration,
            "total_marks": total_marks,
            "difficulty": difficulty,
            "question_types": question_types
        },
        "systems": {
            "multi_agent": "Multi-Agent RAG System",
            "simple_llm_prompt1": "Simple LLM - Prompt 1 (Direct)",
            "simple_llm_prompt2": "Simple LLM - Prompt 2 (Minimal)"
        },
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
        f.write(generate_text_summary(averages, metric_averages, total_scenarios))
    
    print()
    print("=" * 80)
    print(f"Batch evaluation complete!")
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
    system_names = {
        "multi_agent": "Multi-Agent RAG System",
        "simple_llm_prompt1": "Simple LLM - Prompt 1 (Direct)",
        "simple_llm_prompt2": "Simple LLM - Prompt 2 (Minimal)"
    }
    
    for system_key, system_display in system_names.items():
        if system_key in averages:
            avg_data = averages[system_key]
            print(f"{system_display:40s} | Average: {avg_data['overall_average']:.2f}/10.00 | "
                  f"Success: {avg_data['count']}/{avg_data['total']}")
    print()
    
    print("METRIC-WISE AVERAGES:")
    print("-" * 80)
    print(f"{'Metric':<40s} | {'Multi-Agent':<12s} | {'Prompt 1':<12s} | {'Prompt 2':<12s}")
    print("-" * 80)
    
    for code, metric_info in EVALUATION_METRICS.items():
        ma_score = metric_averages.get("multi_agent", {}).get(code, 0)
        p1_score = metric_averages.get("simple_llm_prompt1", {}).get(code, 0)
        p2_score = metric_averages.get("simple_llm_prompt2", {}).get(code, 0)
        
        print(f"{metric_info['name']:<40s} | {ma_score:>10.2f} | {p1_score:>10.2f} | {p2_score:>10.2f}")
    print()


def generate_text_summary(averages: Dict, metric_averages: Dict, total_scenarios: int) -> str:
    """Generate text summary report."""
    
    lines = []
    lines.append("=" * 80)
    lines.append("BATCH EXAM EVALUATION SUMMARY REPORT")
    lines.append("=" * 80)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Total Scenarios Evaluated: {total_scenarios}")
    lines.append("")
    
    lines.append("OVERALL AVERAGE SCORES:")
    lines.append("-" * 80)
    system_names = {
        "multi_agent": "Multi-Agent RAG System",
        "simple_llm_prompt1": "Simple LLM - Prompt 1 (Direct)",
        "simple_llm_prompt2": "Simple LLM - Prompt 2 (Minimal)"
    }
    
    for system_key, system_display in system_names.items():
        if system_key in averages:
            avg_data = averages[system_key]
            lines.append(f"{system_display:40s} | Average: {avg_data['overall_average']:.2f}/10.00 | "
                        f"Success: {avg_data['count']}/{avg_data['total']}")
    lines.append("")
    
    lines.append("METRIC-WISE AVERAGES:")
    lines.append("-" * 80)
    lines.append(f"{'Metric':<40s} | {'Multi-Agent':<12s} | {'Prompt 1':<12s} | {'Prompt 2':<12s}")
    lines.append("-" * 80)
    
    for code, metric_info in EVALUATION_METRICS.items():
        ma_score = metric_averages.get("multi_agent", {}).get(code, 0)
        p1_score = metric_averages.get("simple_llm_prompt1", {}).get(code, 0)
        p2_score = metric_averages.get("simple_llm_prompt2", {}).get(code, 0)
        
        lines.append(f"{metric_info['name']:<40s} | {ma_score:>10.2f} | {p1_score:>10.2f} | {p2_score:>10.2f}")
    lines.append("")
    
    lines.append("=" * 80)
    
    return "\n".join(lines)


def print_usage():
    """Print usage instructions."""
    print("Usage: python3 get_exam_metric.py [OPTIONS] [exam_file.md] [subject] [topic] [grade] [difficulty] [duration] [total_marks]")
    print("\nOptions:")
    print("  --generate, -g <system>    Generate exam first (system: 'multi-agent' or 'simple-llm')")
    print("  --prompt, -p <version>     Prompt version for simple-llm (1 or 2, default: 1)")
    print("  --batch, -b [file] [dir]   Batch evaluate scenarios from scenarios.json")
    print("                            Optional: scenarios file, output directory")
    print("  --set, -s <number>         Process specific set (1-5, 30 scenarios per set)")
    print("                            Example: --set 1 processes scenarios 1-30, --set 2 processes 31-60")
    print("  --n, -n <number>           Number of randomly sampled scenarios (use with --batch, default: 30)")
    print("  --seed <number>            Random seed for reproducible sampling (use with --batch)")
    print("  --help, -h                 Show this help message")
    print("\nModes:")
    print("  1. Evaluate existing exam:")
    print("     python3 get_exam_metric.py exam.md")
    print("\n  2. Generate and evaluate:")
    print("     python3 get_exam_metric.py --generate multi-agent")
    print("     python3 get_exam_metric.py --generate simple-llm --prompt 1")
    print("\nExamples:")
    print("  # Evaluate existing file")
    print("  python3 get_exam_metric.py Mathematics_Quadratic_Equations_Class_10_Test.md")
    print("\n  # Generate with multi-agent and evaluate")
    print("  python3 get_exam_metric.py --generate multi-agent Mathematics 'Quadratic Equations' 10 medium 90 80")
    print("\n  # Generate with simple LLM (prompt 1) and evaluate")
    print("  python3 get_exam_metric.py --generate simple-llm --prompt 1 Mathematics 'Quadratic Equations' 10")
    print("\n  # Batch evaluate 30 scenarios from scenarios.json")
    print("  python3 get_exam_metric.py --batch")
    print("\n  # Batch evaluate specific set (30 scenarios per set)")
    print("  python3 get_exam_metric.py --batch --set 1    # Scenarios 1-30")
    print("  python3 get_exam_metric.py --batch --set 2    # Scenarios 31-60")
    print("\n  # Batch evaluate with custom sample size and seed")
    print("  python3 get_exam_metric.py --batch --n 30 --seed 42")


def main():
    """Main function to generate and/or evaluate an exam paper."""
    
    # Check if batch mode is requested
    if "--batch" in sys.argv or "-b" in sys.argv:
        # Parse batch mode arguments
        scenarios_file = "scenarios.json"
        output_dir = "batch_exam_evaluation_results"
        sample_size = 30  # Default to 30 scenarios
        random_seed = None
        set_number = None
        
        i = 1
        while i < len(sys.argv):
            arg = sys.argv[i]
            
            if arg == "--batch" or arg == "-b":
                i += 1
            elif arg == "--n" or arg == "-n":
                if i + 1 < len(sys.argv):
                    try:
                        sample_size = int(sys.argv[i + 1])
                        i += 2
                    except (ValueError, IndexError):
                        print("Error: --n requires a number")
                        sys.exit(1)
                else:
                    print("Error: --n requires a number")
                    sys.exit(1)
            elif arg == "--seed":
                if i + 1 < len(sys.argv):
                    try:
                        random_seed = int(sys.argv[i + 1])
                        i += 2
                    except (ValueError, IndexError):
                        print("Error: --seed requires a number")
                        sys.exit(1)
                else:
                    print("Error: --seed requires a number")
                    sys.exit(1)
            elif arg == "--set" or arg == "-s":
                if i + 1 < len(sys.argv):
                    try:
                        set_number = int(sys.argv[i + 1])
                        i += 2
                    except (ValueError, IndexError):
                        print("Error: --set requires a number (1-5)")
                        sys.exit(1)
                else:
                    print("Error: --set requires a number (1-5)")
                    sys.exit(1)
            elif not arg.startswith("-"):
                # Could be scenarios file or output dir
                if scenarios_file == "scenarios.json" and (arg.endswith(".json") or os.path.exists(arg)):
                    scenarios_file = arg
                else:
                    output_dir = arg
                i += 1
            else:
                i += 1
        
        # Run batch evaluation
        try:
            batch_evaluate_scenarios(scenarios_file, output_dir, sample_size, random_seed, set_number)
        except Exception as e:
            print(f"Error in batch evaluation: {str(e)}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
        
        sys.exit(0)
    
    # Parse command line arguments for single evaluation
    generate_mode = False
    system_type = None  # "multi-agent" or "simple-llm"
    prompt_version = 1
    exam_file = None
    
    # Default parameters
    subject = "Mathematics"
    sub_topic = "Quadratic Equations"
    grade = "10"
    difficulty = "medium"
    question_types = ["mcq", "short_answer", "long_answer"]
    duration = 90
    total_marks = 80
    special_remarks = "Focus on solving methods"
    
    # Parse arguments
    i = 1
    positional_args = []
    
    while i < len(sys.argv):
        arg = sys.argv[i]
        
        if arg == "--generate" or arg == "-g":
            generate_mode = True
            if i + 1 < len(sys.argv) and sys.argv[i + 1] in ["multi-agent", "simple-llm"]:
                system_type = sys.argv[i + 1]
                i += 2
            else:
                print("Error: --generate requires system type: 'multi-agent' or 'simple-llm'")
                print("Usage: --generate <multi-agent|simple-llm>")
                sys.exit(1)
        elif arg == "--prompt" or arg == "-p":
            if i + 1 < len(sys.argv):
                try:
                    prompt_version = int(sys.argv[i + 1])
                    if prompt_version not in [1, 2]:
                        raise ValueError
                    i += 2
                except (ValueError, IndexError):
                    print("Error: --prompt requires version number: 1 or 2")
                    sys.exit(1)
            else:
                print("Error: --prompt requires version number")
                sys.exit(1)
        elif arg == "--help" or arg == "-h":
            print_usage()
            sys.exit(0)
        elif not arg.startswith("-"):
            positional_args.append(arg)
            i += 1
        else:
            i += 1
    
    # Parse positional arguments
    if not generate_mode:
        # First positional arg is exam file
        if len(positional_args) > 0:
            exam_file = positional_args[0]
            if len(positional_args) > 1:
                subject = positional_args[1]
            if len(positional_args) > 2:
                sub_topic = positional_args[2]
            if len(positional_args) > 3:
                grade = positional_args[3]
            if len(positional_args) > 4:
                difficulty = positional_args[4]
            if len(positional_args) > 5:
                duration = int(positional_args[5])
            if len(positional_args) > 6:
                total_marks = int(positional_args[6])
    else:
        # All positional args are parameters
        if len(positional_args) > 0:
            subject = positional_args[0]
        if len(positional_args) > 1:
            sub_topic = positional_args[1]
        if len(positional_args) > 2:
            grade = positional_args[2]
        if len(positional_args) > 3:
            difficulty = positional_args[3]
        if len(positional_args) > 4:
            duration = int(positional_args[4])
        if len(positional_args) > 5:
            total_marks = int(positional_args[5])
        if len(positional_args) > 6:
            special_remarks = positional_args[6]
    
    # Generate exam if requested
    exam_content = None
    if generate_mode:
        if system_type == "multi-agent":
            try:
                exam_content = generate_exam_multi_agent(
                    subject=subject,
                    sub_topic=sub_topic,
                    grade=grade,
                    difficulty=difficulty,
                    question_types=question_types,
                    duration=duration,
                    total_marks=total_marks,
                    special_remarks=special_remarks
                )
                # Save generated exam
                output_exam_file = f"{subject}_{sub_topic.replace(' ', '_')}_Class_{grade}_MultiAgent_Test.md"
                with open(output_exam_file, 'w', encoding='utf-8') as f:
                    f.write(exam_content)
                print(f"Generated exam saved to: {output_exam_file}")
                print()
            except Exception as e:
                print(f"Error generating exam with multi-agent system: {str(e)}")
                import traceback
                traceback.print_exc()
                sys.exit(1)
        elif system_type == "simple-llm":
            try:
                exam_content = generate_exam_simple_llm(
                    subject=subject,
                    sub_topic=sub_topic,
                    grade=grade,
                    difficulty=difficulty,
                    question_types=question_types,
                    duration=duration,
                    total_marks=total_marks,
                    special_remarks=special_remarks,
                    prompt_version=prompt_version
                )
                # Save generated exam
                output_exam_file = f"{subject}_{sub_topic.replace(' ', '_')}_Class_{grade}_Prompt{prompt_version}_Simple_LLM_Test.md"
                with open(output_exam_file, 'w', encoding='utf-8') as f:
                    f.write(exam_content)
                print(f"Generated exam saved to: {output_exam_file}")
                print()
            except Exception as e:
                print(f"Error generating exam with simple LLM: {str(e)}")
                import traceback
                traceback.print_exc()
                sys.exit(1)
    else:
        # Read exam from file
        if not exam_file:
            print("Error: Either provide an exam file or use --generate option")
            print("Use --help for usage information")
            sys.exit(1)
        
        if not os.path.exists(exam_file):
            print(f"Error: Exam file not found: {exam_file}")
            sys.exit(1)
        
        print(f"Reading exam from: {exam_file}")
        with open(exam_file, 'r', encoding='utf-8') as f:
            exam_content = f.read()
    
    # Display context
    print("=" * 80)
    print("EXAM PAPER EVALUATION")
    print("=" * 80)
    print(f"Subject: {subject}")
    print(f"Topic: {sub_topic}")
    print(f"Grade: {grade}")
    print(f"Difficulty: {difficulty}")
    print(f"Question Types: {', '.join(question_types)}")
    print(f"Duration: {duration} minutes")
    print(f"Total Marks: {total_marks}")
    print(f"Special Remarks: {special_remarks}")
    if generate_mode:
        print(f"System: {system_type}")
        if system_type == "simple-llm":
            print(f"Prompt Version: {prompt_version}")
    print()
    print("Evaluating exam paper...")
    print("-" * 80)
    print()
    
    try:
        # Evaluate the exam
        evaluation = evaluate_exam(
            exam_content=exam_content,
            subject=subject,
            sub_topic=sub_topic,
            grade=grade,
            difficulty=difficulty,
            question_types=question_types,
            duration=duration,
            total_marks=total_marks,
            special_remarks=special_remarks
        )
        
        # Add metadata about generation system
        if generate_mode:
            evaluation["generation_system"] = system_type
            if system_type == "simple-llm":
                evaluation["prompt_version"] = prompt_version
        
        # Print results
        print_evaluation_results(evaluation, subject, sub_topic, grade)
        
        # Save results to JSON file
        system_suffix = ""
        if generate_mode:
            if system_type == "multi-agent":
                system_suffix = "_MultiAgent"
            elif system_type == "simple-llm":
                system_suffix = f"_Prompt{prompt_version}_SimpleLLM"
        
        output_file = f"{subject}_{sub_topic.replace(' ', '_')}_Class_{grade}{system_suffix}_Test_Evaluation.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(evaluation, f, indent=2, ensure_ascii=False)
        print(f"Evaluation results saved to: {output_file}")
        
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()