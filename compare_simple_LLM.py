#!/usr/bin/env python3
"""
Comparison Script: Single LLM with Simple Prompting
This script generates lessons using a single LLM call with a comprehensive prompt,
without RAG or multi-agent architecture.
"""

import sys
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check for OPENAI_API_KEY
if not os.getenv("OPENAI_API_KEY"):
    print("ERROR: OPENAI_API_KEY environment variable is not set!")
    print("Please set it using one of the following methods:")
    print("  1. Export it: export OPENAI_API_KEY='your-key-here'")
    print("  2. Create a .env file with: OPENAI_API_KEY=your-key-here")
    print("  3. Pass it when running: OPENAI_API_KEY='your-key' python3 compare_simple_LLM.py")
    sys.exit(1)

# Initialize OpenAI client
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)

# Model configuration
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 4000


def get_lesson_prompt_1(subject: str, topic: str, grade_level: str, subtopics: str, special_requirements: str) -> tuple:
    """Lesson Prompt 1: Direct and concise."""
    system_prompt = """You are a CBSE teacher creating lesson content for students."""
    
    user_prompt = f"""Create a lesson on {topic} for Class {grade_level} {subject}.

Include:
- Learning objectives
- Main content explanation
- Examples with solutions
- Practice questions

Subtopics: {subtopics if subtopics else "Cover main topic"}
Requirements: {special_requirements if special_requirements else "Standard lesson"}

Format as markdown."""
    
    return system_prompt, user_prompt


def get_lesson_prompt_2(subject: str, topic: str, grade_level: str, subtopics: str, special_requirements: str) -> tuple:
    """Lesson Prompt 2: Minimal and simple."""
    system_prompt = """You are an educational content creator."""
    
    user_prompt = f"""Create a lesson plan for {topic} in {subject} for Class {grade_level} students.

Include explanations, examples, and practice problems. Format as markdown."""
    
    return system_prompt, user_prompt


def generate_lesson_simple_llm(
    subject: str,
    topic: str,
    grade_level: str,
    subtopics: str = "",
    special_requirements: str = "",
    prompt_version: int = 1,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS
) -> str:
    """
    Generate a lesson using a single LLM call with simple prompting.
    
    Args:
        subject: The subject of the lesson (e.g., "Mathematics", "Physics")
        topic: The main topic of the lesson (e.g., "Quadratic Equations", "Electricity")
        grade_level: The grade level (e.g., "10", "10th Grade")
        subtopics: Optional comma-separated list of subtopics
        special_requirements: Optional special requirements or focus areas
        prompt_version: Which prompt to use (1 or 2)
        model: OpenAI model to use
        temperature: Temperature for generation
        max_tokens: Maximum tokens for response
        
    Returns:
        The generated lesson in markdown format
    """
    
    # Select prompt based on version
    if prompt_version == 1:
        system_prompt, user_prompt = get_lesson_prompt_1(subject, topic, grade_level, subtopics, special_requirements)
    elif prompt_version == 2:
        system_prompt, user_prompt = get_lesson_prompt_2(subject, topic, grade_level, subtopics, special_requirements)
    else:
        raise ValueError(f"Invalid prompt_version: {prompt_version}. Must be 1 or 2.")
    
    # Create messages for API call
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    # Call OpenAI API
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        lesson_content = response.choices[0].message.content
        
        return lesson_content
        
    except Exception as e:
        raise Exception(f"Error calling OpenAI API: {str(e)}")


def get_exam_prompt_1(subject: str, sub_topic: str, grade: str, difficulty: str, question_types: list, duration: int, total_marks: int, special_remarks: str) -> tuple:
    """Exam Prompt 1: Minimal and simple."""
    system_prompt = """You are an exam paper creator."""
    
    question_types_str = ", ".join(question_types) if question_types else "mixed"
    user_prompt = f"""Create an exam paper for {sub_topic} in {subject} for Class {grade} students.

Duration: {duration} minutes, Total Marks: {total_marks}, Difficulty: {difficulty}
Question Types: {question_types_str}

Include questions with marks and format as markdown."""
    
    return system_prompt, user_prompt


def generate_exam_simple_llm(
    subject: str,
    sub_topic: str,
    grade: str,
    difficulty: str = "medium",
    question_types: list = None,
    duration: int = 60,
    total_marks: int = 100,
    special_remarks: str = "",
    prompt_version: int = 1,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS
) -> str:
    """
    Generate an exam paper using a single LLM call with simple prompting.
    
    Args:
        subject: The subject of the exam (e.g., "Mathematics", "Physics")
        sub_topic: The main topic of the exam (e.g., "Quadratic Equations", "Electricity")
        grade: The grade level (e.g., "10", "10th Grade")
        difficulty: Difficulty level (e.g., "easy", "medium", "hard")
        question_types: List of question types (e.g., ["mcq", "short_answer"])
        duration: Exam duration in minutes
        total_marks: Total marks for the exam
        special_remarks: Optional special requirements or focus areas
        prompt_version: Which prompt to use (1 or 2)
        model: OpenAI model to use
        temperature: Temperature for generation
        max_tokens: Maximum tokens for response
        
    Returns:
        The generated exam paper in markdown format
    """
    
    if question_types is None:
        question_types = ["mcq", "short_answer"]
    
    # Select prompt based on version
    if prompt_version == 1:
        system_prompt, user_prompt = get_exam_prompt_1(subject, sub_topic, grade, difficulty, question_types, duration, total_marks, special_remarks)
    else:
        raise ValueError(f"Invalid prompt_version: {prompt_version}. Must be 1.")
    
    # Create messages for API call
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    # Call OpenAI API
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        exam_content = response.choices[0].message.content
        
        return exam_content
        
    except Exception as e:
        raise Exception(f"Error calling OpenAI API: {str(e)}")


def generate_lesson_mode(prompt_version: int):
    """Generate lesson using simple LLM."""
    print("=" * 80)
    print("Simple LLM Lesson Generation (Comparison Baseline)")
    print("=" * 80)
    print()
    
    # Example parameters (same as test_lesson_generation.py for comparison)
    subject = "Mathematics"
    topic = "Quadratic Equations"
    grade_level = "10"
    subtopics = "Solving quadratic equations, Discriminant, Nature of roots"
    special_requirements = "Focus on CBSE board exam patterns and include numerical examples"
    
    prompt_descriptions = {
        1: "Direct and concise",
        2: "Minimal and simple"
    }
    
    print(f"Subject: {subject}")
    print(f"Topic: {topic}")
    print(f"Grade Level: {grade_level}")
    print(f"Subtopics: {subtopics}")
    print(f"Special Requirements: {special_requirements}")
    print(f"Prompt Version: {prompt_version} - {prompt_descriptions[prompt_version]}")
    print()
    print("Generating lesson with simple LLM (single prompt, no RAG, no multi-agent)...")
    print("-" * 80)
    print()
    
    try:
        # Generate lesson using simple LLM
        lesson_content = generate_lesson_simple_llm(
            subject=subject,
            topic=topic,
            grade_level=grade_level,
            subtopics=subtopics,
            special_requirements=special_requirements,
            prompt_version=prompt_version
        )
        
        print(lesson_content)
        print()
        print("-" * 80)
        print("Lesson generation completed successfully!")
        
        # Save to file with prompt version in filename
        output_file = f"{subject}_{topic.replace(' ', '_')}_Class_{grade_level}_Prompt{prompt_version}_Simple_LLM_Lesson.md"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(lesson_content)
        print(f"Lesson saved to: {output_file}")
        print()
        print("=" * 80)
        print("This is the baseline for comparison:")
        print(f"- Single LLM call with Prompt {prompt_version} ({prompt_descriptions[prompt_version]})")
        print("- No RAG (Retrieval Augmented Generation)")
        print("- No multi-agent architecture")
        print("=" * 80)
        
    except Exception as e:
        print(f"Error generating lesson: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def generate_exam_mode(prompt_version: int):
    """Generate exam paper using simple LLM."""
    print("=" * 80)
    print("Simple LLM Exam Generation (Comparison Baseline)")
    print("=" * 80)
    print()
    
    # Example parameters for exam generation
    subject = "Mathematics"
    sub_topic = "Quadratic Equations"
    grade = "10"
    difficulty = "medium"
    question_types = ["mcq", "short_answer", "long_answer"]
    duration = 90
    total_marks = 80
    special_remarks = "Focus on solving methods"
    
    prompt_descriptions = {
        1: "Direct and concise",
        2: "Minimal and simple"
    }
    
    print(f"Subject: {subject}")
    print(f"Topic: {sub_topic}")
    print(f"Grade: {grade}")
    print(f"Difficulty: {difficulty}")
    print(f"Question Types: {', '.join(question_types)}")
    print(f"Duration: {duration} minutes")
    print(f"Total Marks: {total_marks}")
    print(f"Special Remarks: {special_remarks}")
    print(f"Prompt Version: {prompt_version} - {prompt_descriptions[prompt_version]}")
    print()
    print("Generating exam paper with simple LLM (single prompt, no RAG, no multi-agent)...")
    print("-" * 80)
    print()
    
    try:
        # Generate exam using simple LLM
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
        
        print(exam_content)
        print()
        print("-" * 80)
        print("Exam generation completed successfully!")
        
        # Save to file with prompt version in filename
        output_file = f"{subject}_{sub_topic.replace(' ', '_')}_Class_{grade}_Prompt{prompt_version}_Simple_LLM_Test.md"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(exam_content)
        print(f"Exam paper saved to: {output_file}")
        print()
        print("=" * 80)
        print("This is the baseline for comparison:")
        print(f"- Single LLM call with Prompt {prompt_version} ({prompt_descriptions[prompt_version]})")
        print("- No RAG (Retrieval Augmented Generation)")
        print("- No multi-agent architecture")
        print("=" * 80)
        
    except Exception as e:
        print(f"Error generating exam: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def print_usage():
    """Print usage instructions."""
    print("Usage:")
    print("  python3 compare_simple_LLM.py <mode> [prompt_version]")
    print()
    print("Modes:")
    print("  lesson  - Generate a lesson")
    print("  exam    - Generate an exam paper (also accepts 'test')")
    print()
    print("Prompt Version (optional, default: 1):")
    print("  1  - Minimal and simple")
    print()
    print("Examples:")
    print("  python3 compare_simple_LLM.py lesson")
    print("  python3 compare_simple_LLM.py lesson 2")
    print("  python3 compare_simple_LLM.py exam")
    print("  python3 compare_simple_LLM.py test")
    print()
    print("You can also set PROMPT_VERSION environment variable:")
    print("  PROMPT_VERSION=2 python3 compare_simple_LLM.py lesson")


def main():
    """Main function to test simple LLM generation (lesson or exam)."""
    # Parse command line arguments
    mode = None
    prompt_version = 1
    
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(1)
    
    # First argument: mode (lesson or exam/test)
    mode_arg = sys.argv[1].lower()
    if mode_arg in ["lesson", "lessons"]:
        mode = "lesson"
    elif mode_arg in ["exam", "test", "exams", "tests"]:
        mode = "exam"
    else:
        print(f"Error: Invalid mode '{sys.argv[1]}'. Must be 'lesson' or 'exam'/'test'")
        print()
        print_usage()
        sys.exit(1)
    
    # Second argument (optional): prompt version
    if len(sys.argv) > 2:
        try:
            prompt_version = int(sys.argv[2])
        except ValueError:
            print(f"Warning: Invalid prompt version '{sys.argv[2]}'. Using default: 1")
            prompt_version = 1
    else:
        # Try to get from environment variable
        prompt_version = int(os.getenv("PROMPT_VERSION", "1"))
    
    if prompt_version != 1:
        print(f"Error: Prompt version must be 1. Got: {prompt_version}")
        sys.exit(1)
    
    # Execute based on mode
    if mode == "lesson":
        generate_lesson_mode(prompt_version)
    elif mode == "exam":
        generate_exam_mode(prompt_version)


if __name__ == "__main__":
    main()
