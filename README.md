# MIRA (Multi-Agent Intelligent Resource Assistant)

A comprehensive multi-agent system for generating educational content including lessons, exam papers, and doubt resolution for CBSE curriculum.

## 📋 Table of Contents

- [Overview](#overview)
- [Setup](#setup)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Main Agent Systems](#main-agent-systems)
- [Evaluation Scripts](#evaluation-scripts)
- [Multi-LLM Experiments](#multi-llm-experiments)
- [Data and Results](#data-and-results)
- [Environment Variables](#environment-variables)

## 🎯 Overview

MIRA consists of three main multi-agent systems:

1. **Lesson Generation** (`final_agentic_m4_RAG_logic.py`) - Generates comprehensive CBSE-aligned lesson plans using specialized agents with RAG capabilities
2. **Exam Paper Generation** (`QPA_2.py`) - Creates CBSE-style exam papers with proper formatting, marking schemes, and question distribution
3. **Doubt Resolution** (`agentic_doubt_solver.py`) - Provides detailed explanations for student doubts with curriculum alignment

Each system uses specialized agents with RAG (Retrieval-Augmented Generation) capabilities to ensure curriculum alignment and high-quality educational content.

## 🚀 Setup

### Prerequisites

- Python 3.8 or higher
- OpenAI API key (required)
- Optional: Anthropic, Google, or Mistral API keys for multi-LLM experiments

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd MIRA-Github
   ```

2. **Create a virtual environment**:
   ```bash
   python3 -m venv venv
   ```

3. **Activate the virtual environment**:
   - On macOS/Linux:
   ```bash
   source venv/bin/activate
   ```
   - On Windows:
   ```bash
   venv\Scripts\activate
   ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Set up environment variables**:
   Create a `.env` file in the project root:
   ```bash
   OPENAI_API_KEY=your_openai_api_key_here
   
   # Optional: For LangSmith tracing
   LANGSMITH_TRACING=true
   LANGSMITH_PROJECT=your_project_name
   LANGCHAIN_API_KEY=your_langchain_api_key
   LANGSMITH_ENDPOINT=https://api.smith.langchain.com
   
   # Optional: For multi-LLM experiments
   ANTHROPIC_API_KEY=your_anthropic_api_key
   GOOGLE_API_KEY=your_google_api_key
   MISTRAL_API_KEY=your_mistral_api_key
   ```

6. **Set up data files**:
   Ensure your data files are in the project root:
   - `scenarios.json` - For lesson/exam scenarios
   - `cbse_student_doubts_dataset.json` - For student doubts dataset

## 📁 Project Structure

```
MIRA-Github/
├── scenarios.json                    # Lesson/exam scenarios (input)
├── cbse_student_doubts_dataset.json  # Student doubts dataset (input)
├── final_agentic_m4_RAG_logic.py    # Lesson generation system
├── QPA_2.py                         # Exam paper generation system
├── get_lesson_metric.py              # Lesson evaluation script
├── get_exam_metric.py                # Exam evaluation script
├── get_doubt_metric.py               # Doubt evaluation script
├── multi_llm_exam_evaluation.py      # Multi-LLM exam experiments
├── multi_llm_doubt_evaluation.py     # Multi-LLM doubt experiments
├── compare_simple_LLM.py             # Simple LLM baseline
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

**Output directories** (created automatically):
- `batch_evaluation_results/` - Lesson evaluation results
- `batch_exam_evaluation_results/` - Exam evaluation results
- `batch_doubt_evaluation_results/` - Doubt evaluation results
- `exam_multi_eval/` - Multi-LLM exam evaluation results
- `doubt_multi_eval/` - Multi-LLM doubt evaluation results

## 🎮 Quick Start

### Testing Individual Agents

#### 1. Lesson Generation (`final_agentic_m4_RAG_logic.py`)

Generate a lesson plan for a specific topic:

```bash
python final_agentic_m4_RAG_logic.py
```

Or customize the parameters in the `__main__` section:
```python
subject = "Mathematics"
topic = "Quadratic Equations"
grade_level = "10"
subtopics = "Solving quadratic equations, Discriminant, Nature of roots"
special_requirements = "Focus on CBSE board exam patterns"
```

The lesson will be saved as: `{Subject}_{Topic}_Class_{Grade}_Lesson.md`

**Example Output:**
- `Mathematics_Quadratic_Equations_Class_10_Lesson.md`

#### 2. Exam Paper Generation (`QPA_2.py`)

Generate a CBSE-style exam paper:

```bash
python QPA_2.py
```

Or customize in the `__main__` section:
```python
sample_config = {
    "grade": "10",
    "subject": "Mathematics",
    "sub_topic": "Quadratic Equations",
    "difficulty": "medium",
    "question_types": ["mcq", "short_answer", "long_answer"],
    "duration": 90,
    "special_remarks": "Focus on solving methods",
    "total_marks": 80
}
```

The exam paper will be saved as: `{Subject}_{Topic}_Class_{Grade}_Test.md`

**Example Output:**
- `Mathematics_Quadratic_Equations_Class_10_Test.md`

#### 3. Doubt Resolution

If you have a doubt resolution system (`agentic_doubt_solver.py`), you can test it similarly. Check the file for usage instructions.

## 📊 Evaluation Scripts

All evaluation scripts automatically create output directories and save results.

### 1. Lesson Evaluation (`get_lesson_metric.py`)

Evaluate a single lesson:
```bash
python get_lesson_metric.py --generate multi-agent Mathematics "Quadratic Equations" 10
```

Evaluate an existing lesson file:
```bash
python get_lesson_metric.py Mathematics_Quadratic_Equations_Class_10_Lesson.md Mathematics "Quadratic Equations" 10
```

**Batch evaluation** (processes scenarios from `scenarios.json`):
```bash
# Evaluate all scenarios
python get_lesson_metric.py --batch

# Evaluate specific set (30 scenarios per set)
python get_lesson_metric.py --batch --set 1    # Scenarios 1-30
python get_lesson_metric.py --batch --set 2    # Scenarios 31-60
python get_lesson_metric.py --batch --set 3    # Scenarios 61-90

# Random sample with seed
python get_lesson_metric.py --batch --n 10 --seed 42
```

**Results Location:**
- `batch_evaluation_results/batch_lesson_evaluation_results_set{N}/`
  - `lessons/` - Generated lessons
  - `evaluations/` - Evaluation JSON files
  - `batch_evaluation_report.json` - Comprehensive report
  - `batch_evaluation_summary.txt` - Text summary

### 2. Exam Paper Evaluation (`get_exam_metric.py`)

Evaluate a single exam:
```bash
python get_exam_metric.py --generate multi-agent Mathematics "Quadratic Equations" 10 medium 90 80
```

Evaluate an existing exam file:
```bash
python get_exam_metric.py Mathematics_Quadratic_Equations_Class_10_Test.md Mathematics "Quadratic Equations" 10
```

**Batch evaluation:**
```bash
# Evaluate 30 scenarios (default)
python get_exam_metric.py --batch

# Evaluate specific set
python get_exam_metric.py --batch --set 1
python get_exam_metric.py --batch --set 2

# Custom sample size
python get_exam_metric.py --batch --n 20 --seed 42
```

**Results Location:**
- `batch_exam_evaluation_results/batch_exam_evaluation_results_set{N}/`
  - `exams/` - Generated exam papers
  - `evaluations/` - Evaluation JSON files
  - `batch_evaluation_report.json` - Comprehensive report
  - `batch_evaluation_summary.txt` - Text summary

### 3. Doubt Resolution Evaluation (`get_doubt_metric.py`)

Evaluate a single doubt:
```bash
python get_doubt_metric.py --generate multi-agent 0
```

**Batch evaluation** (processes doubts from `cbse_student_doubts_dataset.json`):
```bash
# Evaluate all doubts
python get_doubt_metric.py --batch

# Evaluate specific set (20 doubts per set)
python get_doubt_metric.py --batch --set 1
python get_doubt_metric.py --batch --set 2

# Random sample
python get_doubt_metric.py --batch --n 10 --seed 42
```

**Results Location:**
- `batch_doubt_evaluation_results/batch_doubt_evaluation_results_set{N}/`
  - `responses/` - Generated doubt responses
  - `evaluations/` - Evaluation JSON files
  - `batch_doubt_evaluation_report.json` - Comprehensive report
  - `batch_doubt_evaluation_summary.txt` - Text summary

## 🔬 Multi-LLM Experiments

These scripts test the multi-agent systems with different LLM providers to compare performance.

### 1. Multi-LLM Exam Evaluation (`multi_llm_exam_evaluation.py`)

Test exam generation with different LLMs:

```bash
# Run with all available LLMs
python multi_llm_exam_evaluation.py

# Run with specific LLM
python multi_llm_exam_evaluation.py --llm gpt-4o-mini
python multi_llm_exam_evaluation.py --llm claude-3-haiku
python multi_llm_exam_evaluation.py --llm gemini-2.5-flash
python multi_llm_exam_evaluation.py --llm mistral-small-latest

# Custom set number (default is set 2 = scenarios 31-60)
python multi_llm_exam_evaluation.py --set 1

# Limit number of scenarios (for testing)
python multi_llm_exam_evaluation.py --max-scenarios 5
```

**Supported LLMs:**
- `gpt-4o-mini` (OpenAI)
- `gpt-4.1-mini` (OpenAI)
- `claude-3-haiku` (Anthropic)
- `gemini-2.5-flash` (Google)
- `mistral-small-latest` (Mistral)

**Results Location:**
- `exam_multi_eval/set{N}_{llm_name}/`
  - `exams/` - Generated exam papers
  - `evaluations/` - Evaluation JSON files
  - `batch_evaluation_report.json` - Comprehensive report
  - `batch_evaluation_summary.txt` - Text summary

### 2. Multi-LLM Doubt Evaluation (`multi_llm_doubt_evaluation.py`)

Test doubt resolution with different LLMs:

```bash
# Run with all available LLMs
python multi_llm_doubt_evaluation.py

# Run with specific LLM
python multi_llm_doubt_evaluation.py --llm gpt-4o-mini
python multi_llm_doubt_evaluation.py --llm claude-3-haiku
python multi_llm_doubt_evaluation.py --llm gemini-2.5-flash

# Custom set number (default is set 1 = first 20 doubts)
python multi_llm_doubt_evaluation.py --set 2

# Limit number of doubts (for testing)
python multi_llm_doubt_evaluation.py --max-doubts 5
```

**Results Location:**
- `doubt_multi_eval/set{N}_{llm_name}/`
  - `responses/` - Generated doubt responses
  - `evaluations/` - Evaluation JSON files
  - `batch_evaluation_report.json` - Comprehensive report
  - `batch_evaluation_summary.txt` - Text summary

## 📂 Data and Results

### Input Data Structure

Place your data files in the project root:

- **`scenarios.json`**: Contains lesson/exam scenarios with structure:
  ```json
  {
    "classes": [
      {
        "class": "10",
        "subjects": [
          {
            "subject": "Mathematics",
            "chapters": [
              {
                "chapter": "Quadratic Equations",
                "topics": ["Solving quadratic equations", "Discriminant"]
              }
            ]
          }
        ]
      }
    ]
  }
  ```

- **`cbse_student_doubts_dataset.json`**: Contains student doubts with structure:
  ```json
  {
    "doubts": [
      {
        "subject": "Mathematics",
        "grade": 10,
        "topic": "Quadratic Equations",
        "subtopic": "Discriminant",
        "doubt": "What is the discriminant?",
        "type_of_explanation": "conceptual"
      }
    ]
  }
  ```

### Results Structure

All results are saved in automatically created directories:

```
project_root/
├── batch_evaluation_results/
│   └── batch_lesson_evaluation_results_set{N}/
├── batch_exam_evaluation_results/
│   └── batch_exam_evaluation_results_set{N}/
├── batch_doubt_evaluation_results/
│   └── batch_doubt_evaluation_results_set{N}/
├── exam_multi_eval/
│   └── set{N}_{llm_name}/
└── doubt_multi_eval/
    └── set{N}_{llm_name}/
```

Each evaluation folder contains:
- Generated content (lessons/exams/responses)
- Individual evaluation JSON files
- Comprehensive batch report (JSON)
- Text summary report

## 🔑 Environment Variables

**Required:**
- `OPENAI_API_KEY` - OpenAI API key (required for all systems)

**Optional (for multi-LLM experiments):**
- `ANTHROPIC_API_KEY` - For Claude models
- `GOOGLE_API_KEY` - For Gemini models
- `MISTRAL_API_KEY` - For Mistral models

**Optional (for LangSmith tracing):**
- `LANGSMITH_TRACING` - Set to "true" to enable tracing
- `LANGSMITH_PROJECT` - Project name for LangSmith
- `LANGCHAIN_API_KEY` - LangChain API key
- `LANGSMITH_ENDPOINT` - LangSmith endpoint URL

## 📝 Notes

- All scripts automatically create necessary directories if they don't exist
- Evaluation scripts use GPT-4o-mini as the evaluator by default
- Batch evaluations can take significant time depending on the number of scenarios
- Multi-LLM experiments require API keys for the respective providers
- Results are saved in JSON format for easy analysis and comparison
- The system uses RAG (Retrieval-Augmented Generation) for curriculum alignment

## 🐛 Troubleshooting

1. **Import errors**: Make sure you've activated the virtual environment and installed all dependencies from `requirements.txt`
2. **API key errors**: Verify your `.env` file is in the project root and contains valid API keys
3. **File not found errors**: Ensure data files (`scenarios.json`, `cbse_student_doubts_dataset.json`) are in the project root
4. **Permission errors**: Check that you have write permissions for creating output directories
5. **Module not found**: Activate your virtual environment and run `pip install -r requirements.txt` again

## 📄 License

[Add your license information here]

## 🤝 Contributing

[Add contribution guidelines here]
