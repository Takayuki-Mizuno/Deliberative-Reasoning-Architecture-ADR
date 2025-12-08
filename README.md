# Architecture for Deliberative Reasoning (ADR)

This repository contains the official reference implementation for the paper:

**"Architecture for Deliberative Reasoning (ADR): A Computational Model of Facilitated Dialogue for Societal Questions"** *Takayuki Mizuno (ABCSS2025 @ IEEE BigData 2025)*


ADR is a multi-agent AI framework designed to tackle open-ended societal questions. Unlike standard CoT, ADR introduces a **Facilitator AI** that dynamically generates personas and moderates the debate.

## 📂 Repository Structure

| File | Architecture | Description |
| :--- | :--- | :--- |
| **`ADR.py`** | **ADR (Proposed)** | Facilitated multi-agent deliberation. |
| `CoT.py` | CoT | Single-agent Chain-of-Thought with majority voting. |
| `ToT.py` | Tree of Thoughts | Tree search algorithm producing a strategic report. |
| `Reflexion.py` | Reflexion | Iterative self-refinement. |
| `MACoT.py` | MACoT | Unmoderated multi-agent roundtable discussion. |
| `Evaluation.py` | Judge | Automated evaluation script using LLM. |

## 🚀 Quick Start

### 1. Prerequisites
```bash
pip install openai pandas
```

### 2. Usage

#### Run ADR (Proposed Method)
```bash
python ADR.py --problem "Should AI development be regulated?"
```

#### Run Baselines (Examples)
```bash
# Chain-of-Thought
python CoT.py --problem "Is nuclear energy vital?" --n_chains 5

# Tree of Thoughts
python ToT.py --problem "How to reduce traffic?" --depth 3
```

#### Run Evaluation (LLM-as-a-judge)
```bash
python Evaluation.py --input_file answers.json --model gpt-4o
```

## 📜 Citation

```bibtex
@inproceedings{mizuno2025adr,
  title        = {Architecture for Deliberative Reasoning (ADR)},
  author       = {Mizuno, Takayuki},
  booktitle    = {Proceedings of the 2025 IEEE International Conference on Big Data (IEEE BigData 2025)},
  year         = {2025},
  organization = {IEEE},
  note         = {The 10th International Workshop on Application of Big Data for Computational Social Science (ABCSS2025 @ IEEE BigData 2025)}
}
```

## 📄 License
Apache-2.0 license.
