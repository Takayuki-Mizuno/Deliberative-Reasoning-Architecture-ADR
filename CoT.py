"""
Architecture for Deliberative Reasoning (ADR)
Baseline Implementation: Single-Agent Chain-of-Thought (CoT) with Self-Consistency

Reference:
    T. Mizuno, "Architecture for Deliberative Reasoning (ADR): A Computational Model 
    of Facilitated Dialogue for Societal Questions," IEEE BigData 2025.

Repository:
    https://github.com/Takayuki-Mizuno/Deliberative-Reasoning-Architecture-ADR

Description:
    This script implements the CoT baseline described in the paper.
    It generates N independent reasoning chains and uses an LLM-based judge 
    to cluster the answers and select the final conclusion via majority vote.
"""

import os
import re
import json
import argparse
import openai
from typing import List, Dict, Any, Tuple, Optional

# --- LLM Client Wrapper ---

class LLMClient:
    """
    Wrapper to manage communication with an LLM API (OpenAI-compatible).
    Compatible with OpenAI, LM Studio, Ollama, vLLM, etc.
    """
    def __init__(self, base_url: str, api_key: str, model_name: str, temperature: float = 0.7):
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature

    def generate(self, prompt: str, max_tokens: int = 2048, temperature: Optional[float] = None) -> str:
        """Generates text using the specified prompt."""
        if temperature is None:
            temperature = self.temperature
            
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            return content if content else ""
        except Exception as e:
            print(f"[Error] API call failed: {e}")
            return ""

# --- CoT with Self-Consistency Implementation ---

class SingleAgentCoT:
    """
    Single-agent Chain-of-Thought reasoning with Self-Consistency.
    
    Process:
    1. Generate N independent reasoning chains for the same question.
    2. Use an LLM judge to semantically cluster the answers.
    3. Determine the final answer by majority vote among clusters.
    """
    def __init__(self, llm_client: LLMClient, num_chains: int = 4):
        self.llm = llm_client
        self.num_chains = num_chains

    def _create_generation_prompt(self, problem: str) -> str:
        """
        Standard CoT prompt encouraging step-by-step reasoning.
        """
        return f"""Please provide a detailed explanation of your opinion on the following problem, including your reasoning.
Describe your thought process step-by-step and clearly state your final conclusion.

Your final conclusion must be formatted as "Final Answer: [Conclusion]".

Problem:
{problem}

Chain of Thought:
"""

    def _extract_final_answer(self, text: str) -> str:
        """
        Extracts the text after 'Final Answer:'. 
        Returns the whole text if the marker is missing.
        """
        match = re.search(r"Final Answer:\s*(.*)", text, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        return text.strip()

    def _create_judge_prompt(self, answers: List[str]) -> str:
        """
        Prompt for the LLM judge to cluster similar answers.
        """
        answer_block = ""
        for i, ans in enumerate(answers):
            # Truncate very long answers for the judge context if necessary
            clean_ans = ans[:1000] + "..." if len(ans) > 1000 else ans
            answer_block += f"Answer {i+1}:\n---\n{clean_ans}\n---\n\n"

        return f"""You are an expert at analyzing multiple opinions and identifying central themes.
Carefully read the multiple answers provided below.
Summarize the "core proposal" of each answer in about 10-15 words.
When doing so, group similar proposals under the exact same summary text.

Finally, output the result in the following strict JSON format:
{{
  "Summary of Proposal 1": [list of indices for matching answers],
  "Summary of Proposal 2": [list of indices for matching answers],
  ...
}}

Example:
{{
  "Prioritize measures against declining birthrate": [1, 4],
  "Strengthen national investment in AI": [2],
  "Transition to renewable energy": [3, 5]
}}

### Answers to Analyze
{answer_block}

### JSON Output
"""

    def _cluster_and_elect_answer(self, answers: List[str]) -> Tuple[str, Dict, str]:
        """
        Uses the LLM to cluster answers and selects the majority.
        """
        if not answers:
            return "No valid answers.", {}, ""

        print("\n--- [Judge] Clustering and Voting ---")
        judge_prompt = self._create_judge_prompt(answers)
        
        # Use low temperature for deterministic judging
        judge_response_raw = self.llm.generate(judge_prompt, max_tokens=1024, temperature=0.1)
        
        try:
            # Attempt to find JSON object in response
            json_match = re.search(r'\{.*\}', judge_response_raw, re.DOTALL)
            if not json_match:
                raise json.JSONDecodeError("No JSON found", judge_response_raw, 0)
            
            clusters = json.loads(json_match.group(0))
            
            if not clusters:
                return "Clustering failed.", {}, judge_response_raw

            # Find majority cluster
            most_common_summary = max(clusters, key=lambda k: len(clusters[k]))
            election_results = {summary: len(indices) for summary, indices in clusters.items()}
            return most_common_summary, election_results, judge_response_raw

        except Exception as e:
            print(f"[Warning] Judge parsing failed: {e}")
            # Fallback: treat the first answer as the winner if judging fails
            fallback = answers[0][:50] + "..."
            return fallback, {"Fallback (Parsing Error)": 1}, judge_response_raw

    def _format_output(self, winning_proposal: str, election_results: Dict[str, int]) -> str:
        """Formats the final report."""
        output = f"[Final Adopted Proposal]\n{winning_proposal}\n"
        
        output += "\n[Voting Results]\n"
        sorted_results = sorted(election_results.items(), key=lambda item: item[1], reverse=True)
        for proposal, votes in sorted_results:
            output += f"- {proposal}: {votes} votes\n"
            
        return output

    def run(self, problem: str) -> Dict[str, Any]:
        """Executes the CoT reasoning pipeline."""
        print(f"Problem: {problem}")
        
        # 1. Generate Chains
        prompt = self._create_generation_prompt(problem)
        responses = []
        extracted_answers = []
        
        for i in range(self.num_chains):
            print(f"Generating chain {i+1}/{self.num_chains}...")
            full_text = self.llm.generate(prompt)
            extracted = self._extract_final_answer(full_text)
            
            responses.append(full_text)
            extracted_answers.append(extracted)

        # 2. Judge / Cluster
        winner, results, judge_log = self._cluster_and_elect_answer(extracted_answers)

        # 3. Format Output
        final_text = self._format_output(winner, results)

        return {
            "final_output": final_text,
            "details": {
                "chains": responses,
                "extracted_answers": extracted_answers,
                "judge_raw_output": judge_log,
                "election_results": results
            }
        }

# --- Main Entry Point ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Single-Agent CoT with Self-Consistency")
    
    # API Arguments
    parser.add_argument("--api_base", type=str, default="http://localhost:1234/v1", help="Base URL for LLM API (e.g., LM Studio, Ollama)")
    parser.add_argument("--api_key", type=str, default="lm-studio", help="API Key (if required)")
    parser.add_argument("--model", type=str, default="gemma-3-12b-it", help="Model name to use")
    
    # Task Arguments
    parser.add_argument("--problem", type=str, default="Should Japan implement a carbon tax by 2027?", help="The societal question to discuss")
    parser.add_argument("--n_chains", type=int, default=4, help="Number of reasoning chains for self-consistency (default: 4)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for generation")

    args = parser.parse_args()

    # Initialize Client
    client = LLMClient(
        base_url=args.api_base, 
        api_key=args.api_key, 
        model_name=args.model, 
        temperature=args.temperature
    )

    # Initialize Architecture
    cot_engine = SingleAgentCoT(llm_client=client, num_chains=args.n_chains)

    # Run
    print(f"--- Starting CoT (Self-Consistency k={args.n_chains}) ---")
    result = cot_engine.run(args.problem)

    print("\n" + "="*50)
    print(result["final_output"])
    print("="*50)