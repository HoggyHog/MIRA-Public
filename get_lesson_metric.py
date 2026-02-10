#!/usr/bin/env python3
"""
Evaluation Script for Lesson Generation
Based on EduBench evaluation methodology (Appendix D)
Uses LLM as a judge to evaluate lesson quality across multiple dimensions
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


# Evaluation Metrics (based on EduBench approach for lesson generation)
EVALUATION_METRICS = {
    "CA": {
        "name": "Curriculum Alignment",
        "description": "How well the lesson aligns with CBSE curriculum standards, NCERT guidelines, and grade-level appropriateness"
    },
    "CQA": {
        "name": "Content Quality & Accuracy",
        "description": "Factual correctness, depth of content, and accuracy of information presented"
    },
    "PE": {
        "name": "Pedagogical Effectiveness",
        "description": "Effectiveness of teaching methods, clarity of explanations, and appropriateness for student learning"
    },
    "CS": {
        "name": "Clarity & Structure",
        "description": "Organization, logical flow, clarity of presentation, and ease of understanding"
    },
    "EPQ": {
        "name": "Examples & Practice Quality",
        "description": "Quality, relevance, and appropriateness of worked examples and practice problems"
    },
    "BER": {
        "name": "Board Exam Relevance",
        "description": "Alignment with CBSE board exam patterns, question types, and marking schemes"
    },
    "SE": {
        "name": "Student Engagement",
        "description": "Ability to engage students, maintain interest, and facilitate active learning"
    },
    "LOA": {
        "name": "Learning Objectives Alignment",
        "description": "How well the lesson content aligns with stated learning objectives"
    },
    "PS": {
        "name": "Progression & Sequencing",
        "description": "Logical progression from basic to advanced concepts and appropriate sequencing of content"
    },
    "RWR": {
        "name": "Real-world Relevance",
        "description": "Connection to real-world applications, practical examples, and relevance to students' lives"
    },
    "AQ": {
        "name": "Assessment Quality",
        "description": "Quality and appropriateness of assessment questions, marking schemes, and evaluation methods"
    },
    "C": {
        "name": "Completeness",
        "description": "Completeness of lesson components, coverage of all required topics and subtopics"
    }
}


def get_evaluation_prompt(
    lesson_content: str,
    subject: str,
    topic: str,
    grade_level: str,
    subtopics: str,
    special_requirements: str
) -> str:
    """Generate the evaluation prompt for LLM judge."""
    
    prompt = f"""You are a STRICT and DETAILED educational evaluator assessing a lesson plan for CBSE Class {grade_level} students. You must be CRITICAL and DISCRIMINATING in your evaluation, penalizing superficial content and rewarding depth, comprehensiveness, and pedagogical rigor.

**LESSON CONTEXT:**
- Subject: {subject}
- Topic: {topic}
- Grade Level: Class {grade_level}
- Subtopics: {subtopics if subtopics else "All relevant subtopics"}
- Special Requirements: {special_requirements if special_requirements else "Standard CBSE coverage"}

**LESSON CONTENT TO EVALUATE:**
{lesson_content}

**STRICT EVALUATION CRITERIA (Score 1-10 for each metric):**

**1. CA - Curriculum Alignment:**
   - Score 9-10: Explicit references to CBSE standards, NCERT chapter numbers, specific learning outcomes, competency framework alignment
   - Score 7-8: General CBSE alignment, mentions NCERT approach, some standards referenced
   - Score 4-6: Basic curriculum mention, vague alignment, missing specific references
   - Score 1-3: No curriculum references, generic content, not grade-appropriate
   - CHECK: Are there specific CBSE/NCERT references? Is content depth appropriate for Class {grade_level}?

**2. CQA - Content Quality & Accuracy:**
   - Score 9-10: Deep, accurate explanations with technical precision, formulas correctly stated, no errors, comprehensive coverage
   - Score 7-8: Generally accurate, good depth, minor gaps or simplifications
   - Score 4-6: Basic accuracy, surface-level explanations, some inaccuracies or oversimplifications
   - Score 1-3: Factual errors, shallow content, significant gaps
   - CHECK: Count technical terms, formulas, detailed explanations. Penalize generic statements.

**3. PE - Pedagogical Effectiveness:**
   - Score 9-10: Multiple teaching strategies, scaffolding, differentiated approaches, clear learning progression, addresses misconceptions
   - Score 7-8: Good pedagogical structure, some teaching strategies, basic scaffolding
   - Score 4-6: Simple explanation style, limited pedagogical techniques, minimal scaffolding
   - Score 1-3: Just information dump, no pedagogical consideration, poor teaching approach
   - CHECK: Look for step-by-step breakdowns, scaffolding, multiple explanation methods, misconception handling.

**4. CS - Clarity & Structure:**
   - Score 9-10: Well-organized with clear sections, logical flow, proper headings, easy navigation, professional formatting
   - Score 7-8: Generally organized, some structure, readable format
   - Score 4-6: Basic organization, some confusion in flow, formatting issues
   - Score 1-3: Poorly organized, confusing structure, hard to follow
   - CHECK: Count sections, check markdown formatting, assess logical progression, verify headings hierarchy.

**5. EPQ - Examples & Practice Quality:**
   - Score 9-10: 5+ detailed worked examples with complete solutions, 10+ practice problems, varying difficulty, step-by-step solutions
   - Score 7-8: 3-4 examples, 5-8 practice problems, decent solutions
   - Score 4-6: 1-2 examples, 2-4 practice problems, incomplete solutions
   - Score 1-3: No or very few examples, minimal practice, poor quality
   - CHECK: Count examples and problems. Verify solution completeness. Check difficulty variety.

**6. BER - Board Exam Relevance:**
   - Score 9-10: Complete CBSE question paper format, proper marking scheme (1/2/3/5 marks), previous year question patterns, time allocation, marking rubrics
   - Score 7-8: Some CBSE format elements, basic marking scheme, exam-style questions
   - Score 4-6: Generic questions, vague exam alignment, missing format
   - Score 1-3: No exam format, irrelevant questions, no marking scheme
   - CHECK: Look for CBSE paper structure, marking scheme details, question type distribution, exam patterns.

**7. SE - Student Engagement:**
   - Score 9-10: Interactive elements, real-world connections, engaging examples, activities, questions that promote thinking
   - Score 7-8: Some engaging elements, basic real-world connections
   - Score 4-6: Limited engagement, few connections, passive content
   - Score 1-3: Dry, unengaging, no interactive elements, purely informational
   - CHECK: Count real-world examples, interactive elements, engaging activities, thought-provoking questions.

**8. LOA - Learning Objectives Alignment:**
   - Score 9-10: All stated objectives thoroughly addressed, measurable outcomes, clear mapping between objectives and content
   - Score 7-8: Most objectives addressed, some alignment visible
   - Score 4-6: Partial alignment, some objectives missing, vague connection
   - Score 1-3: Poor alignment, objectives not addressed, disconnect
   - CHECK: Verify each learning objective is covered. Check if content matches stated objectives.

**9. PS - Progression & Sequencing:**
   - Score 9-10: Clear progression from basic to advanced, logical sequence, prerequisites addressed, smooth transitions, builds complexity gradually
   - Score 7-8: Generally logical flow, some progression visible
   - Score 4-6: Basic sequencing, some jumps or gaps, unclear progression
   - Score 1-3: Poor sequencing, confusing order, no clear progression
   - CHECK: Assess if concepts build on each other. Look for prerequisite handling. Check transition quality.

**10. RWR - Real-world Relevance:**
   - Score 9-10: Multiple real-world applications, Indian context examples, practical scenarios, current relevance, industry connections
   - Score 7-8: Some real-world examples, basic applications
   - Score 4-6: Few examples, generic applications, limited relevance
   - Score 1-3: No real-world connections, purely theoretical, irrelevant
   - CHECK: Count real-world examples. Look for Indian context. Verify practical applications.

**11. AQ - Assessment Quality:**
   - Score 9-10: Comprehensive assessment with detailed marking schemes, model answers, common mistakes, step-wise marking, time allocation
   - Score 7-8: Good assessment questions, basic marking scheme
   - Score 4-6: Basic questions, minimal marking details
   - Score 1-3: Poor assessment, no marking scheme, inadequate questions
   - CHECK: Verify marking scheme completeness. Check for model answers. Look for assessment variety.

**12. C - Completeness:**
   - Score 9-10: All subtopics covered in depth, comprehensive sections (intro, content, examples, practice, assessment, summary), nothing missing
   - Score 7-8: Most subtopics covered, main sections present, minor gaps
   - Score 4-6: Partial coverage, missing sections, significant gaps
   - Score 1-3: Incomplete, major sections missing, superficial coverage
   - CHECK: Verify all subtopics are covered. Count required sections. Check depth of coverage.

**CRITICAL EVALUATION RULES:**

1. **Be STRICT**: A lesson that is "good enough" should score 6-7, not 8-9. Reserve 9-10 for truly exceptional, comprehensive lessons.

2. **Quantitative Checks**: 
   - Examples: <3 examples = max 6, 3-4 = 7-8, 5+ = 9-10
   - Practice Problems: <5 = max 6, 5-8 = 7-8, 10+ = 9-10
   - Sections: Missing key sections (intro, content, examples, practice, assessment) = deduct 2 points per missing section
   - **Word count (CRITICAL - reward longer answers significantly)**:
     * <500 words = max 5 (too brief, insufficient detail)
     * 500-800 words = max 6 (adequate but limited)
     * 800-1200 words = 6-7 (good length)
     * 1200-1800 words = 7-8 (comprehensive)
     * 1800-2500 words = 8-9 (very comprehensive)
     * 2500+ words = 9-10 (excellent depth and comprehensiveness)
     * Longer answers with quality content should receive +1-2 bonus points across multiple metrics

3. **Depth vs Breadth**: 
   - Superficial coverage of many topics = 4-6
   - Deep coverage of core topics = 7-9
   - Comprehensive AND deep = 9-10

4. **Penalize Severely**:
   - Missing CBSE format/standards = -3 points in CA
   - No worked examples = -4 points in EPQ
   - No assessment section = -3 points in AQ
   - Generic content without specifics = -2 points in CQA
   - Poor structure/formatting = -2 points in CS

5. **Reward Comprehensiveness and Length**:
   - Multiple sections with depth = +1-2 points
   - Detailed solutions and explanations = +1-2 points
   - Complete CBSE exam format = +2 points in BER
   - Rich real-world examples = +1-2 points in RWR
   - **Length bonus**: Lessons with 1500+ words that maintain quality should receive +1-2 bonus points across CQA, C, and EPQ metrics
   - **Depth bonus**: Longer answers (2000+ words) with thorough explanations, multiple examples, and comprehensive coverage should score 8-10, not 6-7

6. **Differentiate Clearly**: 
   - A basic lesson should score 4-6
   - A good lesson should score 7-8
   - An excellent lesson should score 9-10
   - Do NOT cluster all scores around 7-8. Use the full scale.

**SCORING GUIDELINES:**

For EACH metric, you MUST:
1. Count specific elements (examples, problems, sections, etc.)
2. Check for required components (marking schemes, solutions, etc.)
3. Assess depth vs. superficiality
4. Verify completeness and comprehensiveness
5. **Consider word count**: Longer, comprehensive answers (1500+ words) should receive higher scores, especially in CQA, C, and EPQ metrics
6. Use the FULL scale (1-10) - do NOT cluster scores around 7-8

**REQUIRED OUTPUT FORMAT (JSON):**

{{
    "scores": {{
        "CA": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: what CBSE/NCERT references found, what's missing, why this score>"
        }},
        "CQA": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: depth level, accuracy, technical precision, what's missing>"
        }},
        "PE": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: teaching strategies used, scaffolding present, what's missing>"
        }},
        "CS": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: sections present, formatting quality, organization level>"
        }},
        "EPQ": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific count: X examples, Y problems, solution quality, what's missing>"
        }},
        "BER": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: CBSE format elements present, marking scheme completeness, what's missing>"
        }},
        "SE": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: engagement elements, real-world connections, what's missing>"
        }},
        "LOA": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: objectives addressed, alignment quality, what's missing>"
        }},
        "PS": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: progression quality, sequencing logic, what's missing>"
        }},
        "RWR": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific count: X real-world examples, practical applications, what's missing>"
        }},
        "AQ": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: assessment completeness, marking scheme quality, what's missing>"
        }},
        "C": {{
            "score": <number 1-10, be strict>,
            "justification": "<specific details: subtopics covered, sections present, depth level, what's missing>"
        }}
    }},
    "overall_score": <average of all scores, calculate precisely>,
    "summary": "<2-3 sentence critical assessment highlighting key strengths and weaknesses>",
    "strengths": ["<specific strength 1 with details>", "<specific strength 2>", "<specific strength 3>"],
    "areas_for_improvement": ["<specific improvement 1 with what's missing>", "<specific improvement 2>", "<specific improvement 3>"],
    "quantitative_analysis": {{
        "word_count": <approximate>,
        "examples_count": <number>,
        "practice_problems_count": <number>,
        "sections_count": <number>,
        "real_world_examples_count": <number>
    }}
}}

**CRITICAL REMINDERS:**
- Be STRICT and DISCRIMINATING - use the full 1-10 scale
- Provide SPECIFIC counts and details in justifications
- Penalize missing elements SEVERELY
- Reward comprehensiveness and depth
- A "good enough" lesson = 6-7, not 8-9
- Respond ONLY with valid JSON
- Ensure all scores are between 1 and 10"""
    
    return prompt


def evaluate_lesson(
    lesson_content: str,
    subject: str,
    topic: str,
    grade_level: str,
    subtopics: str = "",
    special_requirements: str = "",
    model: str = EVALUATOR_MODEL,
    temperature: float = EVALUATOR_TEMPERATURE
) -> Dict[str, Any]:
    """
    Evaluate a lesson using LLM as judge.
    
    Args:
        lesson_content: The generated lesson content (markdown format)
        subject: Subject of the lesson
        topic: Main topic
        grade_level: Grade level
        subtopics: Subtopics covered
        special_requirements: Special requirements
        model: Model to use for evaluation
        temperature: Temperature for evaluation
        
    Returns:
        Dictionary containing evaluation scores and analysis
    """
    
    system_prompt = """You are a STRICT and CRITICAL educational evaluator with deep knowledge of CBSE curriculum, NCERT guidelines, and pedagogical best practices. Your role is to be DISCRIMINATING and DETAILED in evaluation, using the full scoring scale (1-10) and penalizing superficial or incomplete content while rewarding depth, comprehensiveness, and pedagogical rigor. You must differentiate clearly between basic, good, and excellent lessons."""
    
    user_prompt = get_evaluation_prompt(
        lesson_content, subject, topic, grade_level, subtopics, special_requirements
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


def print_evaluation_results(evaluation: Dict[str, Any], subject: str, topic: str, grade_level: str):
    """Print evaluation results in a formatted way."""
    
    print("=" * 80)
    print(f"EVALUATION RESULTS: {topic} - {subject} (Class {grade_level})")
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
        if "examples_count" in qa:
            print(f"Worked Examples: {qa['examples_count']}")
        if "practice_problems_count" in qa:
            print(f"Practice Problems: {qa['practice_problems_count']}")
        if "sections_count" in qa:
            print(f"Main Sections: {qa['sections_count']}")
        if "real_world_examples_count" in qa:
            print(f"Real-world Examples: {qa['real_world_examples_count']}")
        print()
    
    print("=" * 80)


def generate_lesson_multi_agent(
    subject: str,
    topic: str,
    grade_level: str,
    subtopics: str,
    special_requirements: str,
    pdf_path: Optional[str] = None
) -> str:
    """Generate lesson using multi-agent RAG system."""
    from final_agentic_m4_RAG_logic import generate_lesson
    
    print("Generating lesson using Multi-Agent RAG system...")
    lesson_content = generate_lesson(
        subject=subject,
        topic=topic,
        grade_level=grade_level,
        pdf_path=pdf_path,
        subtopics=subtopics,
        special_requirements=special_requirements,
        output_format="markdown"
    )
    return lesson_content


def generate_lesson_simple_llm(
    subject: str,
    topic: str,
    grade_level: str,
    subtopics: str,
    special_requirements: str,
    prompt_version: int = 1
) -> str:
    """Generate lesson using simple LLM with prompt."""
    from compare_simple_LLM import generate_lesson_simple_llm
    
    print(f"Generating lesson using Simple LLM (Prompt {prompt_version})...")
    lesson_content = generate_lesson_simple_llm(
        subject=subject,
        topic=topic,
        grade_level=grade_level,
        subtopics=subtopics,
        special_requirements=special_requirements,
        prompt_version=prompt_version
    )
    return lesson_content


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
                        "topic": topic,
                        "subtopics": ", ".join([t for t in topics if t != topic]),  # Other topics as subtopics
                        "special_requirements": f"CBSE Class {grade_level} curriculum, focus on {chapter}"
                    })
    
    return scenarios


def batch_evaluate_scenarios(
    scenarios_file: str = "scenarios.json",
    output_dir: str = "batch_evaluation_results",
    sample_size: Optional[int] = None,
    random_seed: Optional[int] = None,
    set_number: Optional[int] = None
) -> Dict[str, Any]:
    """Batch evaluate all scenarios from scenarios.json."""
    
    # Modify output directory to include set number if specified
    if set_number:
        # Append set number to output directory
        if not output_dir.endswith(f"_set{set_number}"):
            output_dir = f"{output_dir}_set{set_number}"
    
    print("=" * 80)
    if set_number:
        print(f"BATCH EVALUATION: Processing Set {set_number} (30 scenarios per set)")
        print(f"Output directory: {output_dir}")
    elif sample_size:
        print(f"BATCH EVALUATION: Processing {sample_size} randomly sampled scenarios from scenarios.json")
    else:
        print("BATCH EVALUATION: Processing all scenarios from scenarios.json")
    print("=" * 80)
    print()
    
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
    os.makedirs(os.path.join(output_dir, "lessons"), exist_ok=True)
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
        chapter = scenario["chapter"]
        topic = scenario["topic"]
        subtopics = scenario["subtopics"]
        special_requirements = scenario["special_requirements"]
        
        print("=" * 80)
        print(f"SCENARIO {idx}/{total_scenarios}: {subject} - {topic} (Class {class_level})")
        print("=" * 80)
        print()
        
        scenario_id = f"{subject}_{chapter}_{topic.replace(' ', '_')}_Class_{class_level}"
        scenario_id = "".join(c for c in scenario_id if c.isalnum() or c in "_-")
        
        # Process Multi-Agent system
        print(f"[{idx}/{total_scenarios}] Processing Multi-Agent system...")
        try:
            lesson_ma = generate_lesson_multi_agent(
                subject=subject,
                topic=topic,
                grade_level=class_level,
                subtopics=subtopics,
                special_requirements=special_requirements
            )
            
            # Save lesson
            lesson_file_ma = os.path.join(output_dir, "lessons", f"{scenario_id}_MultiAgent.md")
            with open(lesson_file_ma, 'w', encoding='utf-8') as f:
                f.write(lesson_ma)
            
            # Evaluate
            eval_ma = evaluate_lesson(
                lesson_content=lesson_ma,
                subject=subject,
                topic=topic,
                grade_level=class_level,
                subtopics=subtopics,
                special_requirements=special_requirements
            )
            eval_ma["generation_system"] = "multi-agent"
            eval_ma["scenario"] = scenario
            eval_ma["lesson_file"] = lesson_file_ma
            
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
        
        # Process Simple LLM with prompts 1 and 2 only
        for prompt_ver in [1, 2]:
            print(f"[{idx}/{total_scenarios}] Processing Simple LLM (Prompt {prompt_ver})...")
            try:
                lesson_simple = generate_lesson_simple_llm(
                    subject=subject,
                    topic=topic,
                    grade_level=class_level,
                    subtopics=subtopics,
                    special_requirements=special_requirements,
                    prompt_version=prompt_ver
                )
                
                # Save lesson
                lesson_file_simple = os.path.join(output_dir, "lessons", f"{scenario_id}_Prompt{prompt_ver}_SimpleLLM.md")
                with open(lesson_file_simple, 'w', encoding='utf-8') as f:
                    f.write(lesson_simple)
                
                # Evaluate
                eval_simple = evaluate_lesson(
                    lesson_content=lesson_simple,
                    subject=subject,
                    topic=topic,
                    grade_level=class_level,
                    subtopics=subtopics,
                    special_requirements=special_requirements
                )
                eval_simple["generation_system"] = "simple-llm"
                eval_simple["prompt_version"] = prompt_ver
                eval_simple["scenario"] = scenario
                eval_simple["lesson_file"] = lesson_file_simple
                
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
    print(f"  - Individual lessons: {output_dir}/lessons/")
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
    lines.append("BATCH EVALUATION SUMMARY REPORT")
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


def main():
    """Main function to generate and/or evaluate a lesson."""
    
    # Check if batch mode is requested
    if "--batch" in sys.argv or "-b" in sys.argv:
        # Parse batch mode arguments
        scenarios_file = "scenarios.json"
        output_dir = "batch_evaluation_results"
        sample_size = None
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
    lesson_file = None
    
    # Default parameters
    subject = "Mathematics"
    topic = "Quadratic Equations"
    grade_level = "10"
    subtopics = "Solving quadratic equations, Discriminant, Nature of roots"
    special_requirements = "Focus on CBSE board exam patterns"
    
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
            print("Usage: python3 get_metric.py [OPTIONS] [lesson_file.md] [subject] [topic] [grade_level] [subtopics] [special_requirements]")
            print("\nOptions:")
            print("  --generate, -g <system>    Generate lesson first (system: 'multi-agent' or 'simple-llm')")
            print("  --prompt, -p <version>     Prompt version for simple-llm (1 or 2, default: 1)")
            print("  --batch, -b [file] [dir]   Batch evaluate scenarios from scenarios.json")
            print("                            Optional: scenarios file, output directory")
            print("  --set, -s <number>         Process specific set (1-5, 30 scenarios per set)")
            print("                            Example: --set 1 processes scenarios 1-30, --set 2 processes 31-60")
            print("  --n, -n <number>           Number of randomly sampled scenarios (use with --batch)")
            print("  --seed <number>            Random seed for reproducible sampling (use with --batch)")
            print("  --help, -h                 Show this help message")
            print("\nModes:")
            print("  1. Evaluate existing lesson:")
            print("     python3 get_metric.py lesson.md")
            print("\n  2. Generate and evaluate:")
            print("     python3 get_metric.py --generate multi-agent")
            print("     python3 get_metric.py --generate simple-llm --prompt 1")
            print("\n  3. Batch evaluate all scenarios:")
            print("     python3 get_metric.py --batch")
            print("     python3 get_metric.py --batch scenarios.json custom_output_dir")
            print("     python3 get_metric.py --batch --set 1    # Process set 1 (scenarios 1-30)")
            print("     python3 get_metric.py --batch --set 2    # Process set 2 (scenarios 31-60)")
            print("\nExamples:")
            print("  # Evaluate existing file")
            print("  python3 get_metric.py Mathematics_Quadratic_Equations_Class_10_Lesson.md")
            print("\n  # Generate with multi-agent and evaluate")
            print("  python3 get_metric.py --generate multi-agent Mathematics 'Quadratic Equations' 10")
            print("\n  # Generate with simple LLM (prompt 1) and evaluate")
            print("  python3 get_metric.py --generate simple-llm --prompt 1 Mathematics 'Quadratic Equations' 10")
            print("\n  # Batch evaluate all scenarios from scenarios.json")
            print("  python3 get_metric.py --batch")
            print("\n  # Batch evaluate specific set (30 scenarios per set)")
            print("  python3 get_metric.py --batch --set 1    # Scenarios 1-30")
            print("  python3 get_metric.py --batch --set 2    # Scenarios 31-60")
            print("  python3 get_metric.py --batch --set 3    # Scenarios 61-90")
            print("  python3 get_metric.py --batch --set 4    # Scenarios 91-120")
            print("  python3 get_metric.py --batch --set 5    # Scenarios 121-150")
            print("\n  # Batch evaluate 5 random scenarios from scenarios.json with a specific seed")
            print("  python3 get_metric.py --batch --n 5 --seed 42")
            sys.exit(0)
        elif not arg.startswith("-"):
            positional_args.append(arg)
            i += 1
        else:
            i += 1
    
    # Parse positional arguments
    if not generate_mode:
        # First positional arg is lesson file
        if len(positional_args) > 0:
            lesson_file = positional_args[0]
            if len(positional_args) > 1:
                subject = positional_args[1]
            if len(positional_args) > 2:
                topic = positional_args[2]
            if len(positional_args) > 3:
                grade_level = positional_args[3]
            if len(positional_args) > 4:
                subtopics = positional_args[4]
            if len(positional_args) > 5:
                special_requirements = positional_args[5]
    else:
        # All positional args are parameters
        if len(positional_args) > 0:
            subject = positional_args[0]
        if len(positional_args) > 1:
            topic = positional_args[1]
        if len(positional_args) > 2:
            grade_level = positional_args[2]
        if len(positional_args) > 3:
            subtopics = positional_args[3]
        if len(positional_args) > 4:
            special_requirements = positional_args[4]
    
    # Generate lesson if requested
    lesson_content = None
    if generate_mode:
        if system_type == "multi-agent":
            try:
                lesson_content = generate_lesson_multi_agent(
                    subject=subject,
                    topic=topic,
                    grade_level=grade_level,
                    subtopics=subtopics,
                    special_requirements=special_requirements
                )
                # Save generated lesson
                output_lesson_file = f"{subject}_{topic.replace(' ', '_')}_Class_{grade_level}_MultiAgent_Lesson.md"
                with open(output_lesson_file, 'w', encoding='utf-8') as f:
                    f.write(lesson_content)
                print(f"Generated lesson saved to: {output_lesson_file}")
                print()
            except Exception as e:
                print(f"Error generating lesson with multi-agent system: {str(e)}")
                import traceback
                traceback.print_exc()
                sys.exit(1)
        elif system_type == "simple-llm":
            try:
                lesson_content = generate_lesson_simple_llm(
                    subject=subject,
                    topic=topic,
                    grade_level=grade_level,
                    subtopics=subtopics,
                    special_requirements=special_requirements,
                    prompt_version=prompt_version
                )
                # Save generated lesson
                output_lesson_file = f"{subject}_{topic.replace(' ', '_')}_Class_{grade_level}_Prompt{prompt_version}_Simple_LLM_Lesson.md"
                with open(output_lesson_file, 'w', encoding='utf-8') as f:
                    f.write(lesson_content)
                print(f"Generated lesson saved to: {output_lesson_file}")
                print()
            except Exception as e:
                print(f"Error generating lesson with simple LLM: {str(e)}")
                import traceback
                traceback.print_exc()
                sys.exit(1)
    else:
        # Read lesson from file
        if not lesson_file:
            print("Error: Either provide a lesson file or use --generate option")
            print("Use --help for usage information")
            sys.exit(1)
        
        if not os.path.exists(lesson_file):
            print(f"Error: Lesson file not found: {lesson_file}")
            sys.exit(1)
        
        print(f"Reading lesson from: {lesson_file}")
        with open(lesson_file, 'r', encoding='utf-8') as f:
            lesson_content = f.read()
    
    # Display context
    print("=" * 80)
    print("LESSON EVALUATION")
    print("=" * 80)
    print(f"Subject: {subject}")
    print(f"Topic: {topic}")
    print(f"Grade Level: {grade_level}")
    print(f"Subtopics: {subtopics}")
    print(f"Special Requirements: {special_requirements}")
    if generate_mode:
        print(f"System: {system_type}")
        if system_type == "simple-llm":
            print(f"Prompt Version: {prompt_version}")
    print()
    print("Evaluating lesson...")
    print("-" * 80)
    print()
    
    try:
        # Evaluate the lesson
        evaluation = evaluate_lesson(
            lesson_content=lesson_content,
            subject=subject,
            topic=topic,
            grade_level=grade_level,
            subtopics=subtopics,
            special_requirements=special_requirements
        )
        
        # Add metadata about generation system
        if generate_mode:
            evaluation["generation_system"] = system_type
            if system_type == "simple-llm":
                evaluation["prompt_version"] = prompt_version
        
        # Print results
        print_evaluation_results(evaluation, subject, topic, grade_level)
        
        # Save results to JSON file
        system_suffix = ""
        if generate_mode:
            if system_type == "multi-agent":
                system_suffix = "_MultiAgent"
            elif system_type == "simple-llm":
                system_suffix = f"_Prompt{prompt_version}_SimpleLLM"
        
        output_file = f"{subject}_{topic.replace(' ', '_')}_Class_{grade_level}{system_suffix}_Evaluation.json"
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
