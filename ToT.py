"""
Architecture for Deliberative Reasoning (ADR)
Baseline Implementation: Tree of Thoughts (ToT)

Reference:
    T. Mizuno, "Architecture for Deliberative Reasoning (ADR): A Computational Model 
    of Facilitated Dialogue for Societal Questions," IEEE BigData 2025.

Repository:
    https://github.com/Takayuki-Mizuno/Deliberative-Reasoning-Architecture-ADR

Description:
    This script implements the Tree of Thoughts (ToT) baseline.
    It performs a search over reasoning steps (thoughts), evaluating the promise 
    of each state to generate a "Strategic Choice Report".
"""

import os
import re
import argparse
import openai
from typing import List, Dict, Any, Optional

# --- LLM Client Wrapper ---

class LLMClient:
    """
    Wrapper to manage communication with an LLM API (OpenAI-compatible).
    """
    def __init__(self, base_url: str, api_key: str, model_name: str, temperature: float = 0.7):
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature

    def generate(self, prompt: str, max_tokens: int = 1024, temperature: Optional[float] = None) -> str:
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

# --- Tree of Thoughts Implementation ---

class ThoughtNode:
    """A node in the ToT search tree representing a state of thought."""
    def __init__(self, state: str, value: float, parent=None, depth: int = 0):
        self.state = state
        self.value = value
        self.parent = parent
        self.depth = depth
    
    def get_last_step(self) -> str:
        """Returns the incremental thought step added at this node."""
        if self.parent and self.parent.state:
            # Remove the parent's state from the beginning to get the diff
            return self.state.replace(self.parent.state, '', 1).strip()
        return self.state

class TreeOfThoughts:
    """
    Implementation of Tree of Thoughts (ToT).
    Performs BFS/Beam search to find the best reasoning path.
    """
    def __init__(self, llm_client: LLMClient, k: int = 3, b: int = 3, max_depth: int = 3):
        self.llm = llm_client
        self.k = k  # Number of thoughts to propose per step
        self.b = b  # Number of states to keep (beam width)
        self.max_depth = max_depth

    def _generate_thoughts(self, state: str, problem: str) -> List[str]:
        """Proposes k possible next steps."""
        prompt = f"""Problem: {problem}
Current state of thought: "{state}"
From this state, propose the next {self.k} different thought steps to solve the problem. List only the thoughts in a numbered list.
1. [Thought 1]
2. [Thought 2]
..."""
        response = self.llm.generate(prompt)
        
        # Extract numbered list items
        thoughts = [re.sub(r'^\d+\.\s*', '', line).strip() for line in response.split('\n') if re.match(r'^\d+\.\s*', line)]
        return thoughts[:self.k]

    def _evaluate_states(self, states: List[str], problem: str) -> List[float]:
        """Evaluates states on a scale of 0.0 to 1.0."""
        values = []
        for state in states:
            prompt = f"""Problem: {problem}
Proposed state of thought: "{state}"
Evaluate how promising this state of thought is for reaching the final correct answer on a scale from 0.0 to 1.0, and return only the number.
Evaluation: """
            # Use low max_tokens for just a number
            response = self.llm.generate(prompt, max_tokens=10, temperature=0.1)
            try:
                # Extract float
                value_match = re.search(r"(\d\.\d+)", response)
                value = float(value_match.group(1)) if value_match else 0.0
                values.append(value)
            except (ValueError, IndexError):
                values.append(0.0)
        return values

    def _create_strategic_report(self, best_node: ThoughtNode, search_history: List[Dict]) -> str:
        """Generates a report summarizing the chosen path and rejected alternatives."""
        print("--- Generating Strategic Choice Report ---")

        # Reconstruct path
        path_nodes = []
        curr = best_node
        while curr:
            path_nodes.append(curr)
            curr = curr.parent
        path_nodes.reverse()

        final_conclusion = best_node.get_last_step()
        
        reasoning_path_str = ""
        for i, node in enumerate(path_nodes):
            if i == 0: continue # Skip root (empty)
            reasoning_path_str += f"{i}. {node.get_last_step()}\n"

        # Analyze a rejected branch (comparison)
        rejected_branch_summary = "No meaningful analysis performed."
        if len(search_history) > 0 and len(path_nodes) > 1:
            # Compare at the first branching point (depth 0 transitions to depth 1)
            depth_to_analyze = 0
            if depth_to_analyze < len(search_history):
                nodes_at_depth = search_history[depth_to_analyze]['nodes']
                winning_node = path_nodes[depth_to_analyze + 1]
                
                # Find siblings that were rejected
                rejected_nodes = [n for n in nodes_at_depth if n.parent == winning_node.parent and n != winning_node]
                
                if rejected_nodes:
                    best_rejected = max(rejected_nodes, key=lambda x: x.value)
                    
                    prompt = f"""You are a strategy analyst.
During a problem-solving process, a critical branching point was reached.
Of the two thought paths below, Path A was chosen, and Path B was rejected.
Based on their content and evaluation scores, briefly explain the strategic reason why Path A was chosen.

### Chosen Path A (Evaluation Score: {winning_node.value:.2f})
{winning_node.get_last_step()}

### Rejected Path B (Evaluation Score: {best_rejected.value:.2f})
{best_rejected.get_last_step()}

### Reason for Strategic Decision
"""
                    rejected_branch_summary = self.llm.generate(prompt, max_tokens=512, temperature=0.2)

        report = f"[Final Conclusion]\n{final_conclusion}\n\n"
        report += f"[Reasoning Path to Conclusion]\n{reasoning_path_str}\n"
        report += f"[Analysis of Main Rejected Branch]\n{rejected_branch_summary}"
        
        return report

    def run(self, problem: str) -> Dict[str, Any]:
        """Executes the ToT search."""
        print(f"Problem: {problem}")
        
        root = ThoughtNode(state="", value=1.0)
        frontier = [root]
        search_history: List[Dict] = []

        for depth in range(self.max_depth):
            print(f"--- Exploring Depth {depth+1}/{self.max_depth} (Frontier size: {len(frontier)}) ---")
            if not frontier: break

            all_new_thoughts = []
            # Expansion
            for node in frontier:
                thoughts = self._generate_thoughts(node.state, problem)
                for thought in thoughts:
                    # Append new thought to history
                    new_state = f"{node.state}\n{thought}".strip()
                    all_new_thoughts.append({'state': new_state, 'parent': node})

            if not all_new_thoughts: break

            # Evaluation
            print(f"Evaluating {len(all_new_thoughts)} new states...")
            values = self._evaluate_states([s['state'] for s in all_new_thoughts], problem)
            
            new_nodes = [ThoughtNode(s['state'], v, s['parent'], depth + 1) for s, v in zip(all_new_thoughts, values)]
            search_history.append({'depth': depth, 'nodes': new_nodes})
            
            # Pruning (keep top b)
            new_nodes.sort(key=lambda x: x.value, reverse=True)
            frontier = new_nodes[:self.b]
            
            print(f"Top scores at depth {depth+1}: {[n.value for n in frontier]}")
        
        if not frontier:
            return {"final_output": "No valid thought path was found.", "details": {}}

        # Select best leaf
        best_node = max(frontier, key=lambda x: x.value)
        strategic_report = self._create_strategic_report(best_node, search_history)

        return {
            "final_output": strategic_report,
            "details": {
                "search_depth": self.max_depth,
                "best_score": best_node.value
            }
        }

# --- Main Entry Point ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Tree of Thoughts (ToT) Architecture")
    
    # API Arguments
    parser.add_argument("--api_base", type=str, default="http://localhost:1234/v1", help="Base URL for LLM API")
    parser.add_argument("--api_key", type=str, default="lm-studio", help="API Key")
    parser.add_argument("--model", type=str, default="gemma-3-12b-it", help="Model name")
    
    # Task Arguments
    parser.add_argument("--problem", type=str, default="Should Japan implement a carbon tax by 2027?", help="The problem to solve")
    
    # ToT Hyperparameters
    parser.add_argument("--k", type=int, default=3, help="Number of thoughts to propose per step")
    parser.add_argument("--b", type=int, default=2, help="Beam width (number of states to keep)")
    parser.add_argument("--depth", type=int, default=3, help="Maximum search depth")
    parser.add_argument("--temperature", type=float, default=0.7, help="Generation temperature")

    args = parser.parse_args()

    # Initialize Client
    client = LLMClient(
        base_url=args.api_base, 
        api_key=args.api_key, 
        model_name=args.model, 
        temperature=args.temperature
    )

    # Initialize Architecture
    tot_engine = TreeOfThoughts(
        llm_client=client, 
        k=args.k, 
        b=args.b, 
        max_depth=args.depth
    )

    # Run
    print(f"--- Starting ToT (k={args.k}, b={args.b}, depth={args.depth}) ---")
    result = tot_engine.run(args.problem)

    print("\n" + "="*50)
    print("--- Strategic Choice Report ---")
    print(result["final_output"])
    print("="*50)