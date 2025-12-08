"""
Architecture for Deliberative Reasoning (ADR)
Baseline Implementation: Iterative Self-Refinement (Reflexion Style)

Reference:
    T. Mizuno, "Architecture for Deliberative Reasoning (ADR): A Computational Model 
    of Facilitated Dialogue for Societal Questions," IEEE BigData 2025.

Repository:
    https://github.com/Takayuki-Mizuno/Deliberative-Reasoning-Architecture-ADR

Description:
    This script implements the Reflexion-style baseline.
    It generates an initial draft and then iteratively critiques and refines 
    the answer for a specified number of rounds.
"""

import os
import argparse
import openai
from typing import Dict, Any, Optional

# --- LLM Client Wrapper ---

class LLMClient:
    """
    Wrapper to manage communication with an LLM API (OpenAI-compatible).
    """
    def __init__(self, base_url: str, api_key: str, model_name: str, temperature: float = 0.7):
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature

    def generate(self, messages: list, temperature: Optional[float] = None, max_tokens: int = 2048) -> str:
        """Generates text using chat completion."""
        if temperature is None:
            temperature = self.temperature
            
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            return content.strip() if content else ""
        except Exception as e:
            print(f"[Error] API call failed: {e}")
            return ""

# --- Reflexion Agent Implementation ---

class ReflexionAgent:
    """
    An agent that uses a multi-step process of thought, reflection (critique),
    and synthesis (refinement) to generate a polished final answer.
    """
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def generate_initial_draft(self, question: str) -> str:
        """Generates the initial draft answer."""
        print("--- Generating Initial Draft ---")
        system_msg = "You are an AI assistant tasked with providing a direct and comprehensive draft answer to the user's question."
        prompt = f"Question: {question}\n\nPlease provide a direct and comprehensive draft answer."
        
        return self.llm.generate(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5
        )

    def self_reflect(self, current_draft: str) -> str:
        """Critically evaluates the current draft."""
        print("--- Performing Self-Reflection (Critique) ---")
        system_msg = "You are a critical reviewer. Your goal is to analyze the provided text to identify weaknesses, logical fallacies, or areas that need more depth."
        prompt = f"Please critically evaluate the following draft text. Provide concise, actionable critique.\n\nDraft Text:\n{current_draft}"
        
        return self.llm.generate(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        
    def refine_draft(self, question: str, current_draft: str, critique: str) -> str:
        """Refines the draft based on the critique."""
        print("--- Refining Draft based on Critique ---")
        system_msg = "You are an expert academic writer. Your task is to synthesize the provided 'Initial Draft' and 'Critique' into a final, polished essay that directly answers the 'Question', without any meta-commentary."
        prompt = f"""
Your output must be ONLY the refined essay itself. Do NOT include any meta-commentary like 'Step 1', 'Based on the critique...', or 'Here is the refined version'. Seamlessly integrate the insights from the 'Critique' to improve upon the 'Draft'.

---
### Question
{question}

### Current Draft
{current_draft}

### Critique of the Draft
{critique}
---

### Refined Essay:
"""
        return self.llm.generate(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt}
            ],
            temperature=0.4
        )

    def run(self, question: str, iterations: int = 3) -> Dict[str, Any]:
        """Executes the iterative refinement loop."""
        print(f"Problem: {question}")
        print(f"Iterations: {iterations}")

        # Step 1: Initial Draft
        current_draft = self.generate_initial_draft(question)
        print(f"\n[Initial Draft generated]\n")
        
        history = [{"step": "initial_draft", "content": current_draft}]

        # Step 2: Refinement Loop
        for i in range(iterations):
            print(f"\n--- Iteration {i+1}/{iterations} ---")
            
            # Critique
            critique = self.self_reflect(current_draft)
            print(f"[Critique generated]")
            
            # Refine
            refined_draft = self.refine_draft(question, current_draft, critique)
            print(f"[Refined Draft generated]")
            
            # Update state
            current_draft = refined_draft
            
            # Log history
            history.append({
                "iteration": i+1,
                "critique": critique,
                "refined_draft": refined_draft
            })

        return {
            "final_output": current_draft,
            "details": {
                "history": history
            }
        }

# --- Main Entry Point ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Reflexion (Iterative Self-Refinement) Architecture")
    
    # API Arguments
    parser.add_argument("--api_base", type=str, default="http://localhost:1234/v1", help="Base URL for LLM API")
    parser.add_argument("--api_key", type=str, default="lm-studio", help="API Key")
    parser.add_argument("--model", type=str, default="gemma-3-12b-it", help="Model name")
    
    # Task Arguments
    parser.add_argument("--question", type=str, default="Should Japan implement a carbon tax by 2027?", help="The question to be answered")
    parser.add_argument("--iterations", type=int, default=3, help="Number of refinement iterations (default: 3)")

    args = parser.parse_args()

    # Initialize Client
    client = LLMClient(
        base_url=args.api_base, 
        api_key=args.api_key, 
        model_name=args.model
    )

    # Initialize Agent
    agent = ReflexionAgent(llm_client=client)

    # Run
    result = agent.run(args.question, iterations=args.iterations)

    print("\n" + "="*50)
    print("--- Final Polished Essay ---")
    print(result["final_output"])
    print("="*50)