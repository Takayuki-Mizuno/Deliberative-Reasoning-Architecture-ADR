"""
Architecture for Deliberative Reasoning (ADR)
Baseline Implementation: Standard Multi-Agent CoT (MACoT)

Reference:
    T. Mizuno, "Architecture for Deliberative Reasoning (ADR): A Computational Model 
    of Facilitated Dialogue for Societal Questions," IEEE BigData 2025.

Repository:
    https://github.com/Takayuki-Mizuno/Deliberative-Reasoning-Architecture-ADR

Description:
    This script implements the Standard MACoT baseline.
    Multiple agents with fixed personas engage in an unmoderated roundtable discussion,
    followed by a final synthesis step that generates a "Debate Digest".
"""

import os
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

    def generate(self, prompt: str, temperature: Optional[float] = None, max_tokens: int = 2048) -> str:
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
            return content.strip() if content else ""
        except Exception as e:
            print(f"[Error] API call failed: {e}")
            return ""

# --- MACoT Implementation ---

class StandardMACoT:
    """
    Standard Multi-Agent Chain-of-Thought.
    Phase 1: Roundtable discussion among agents (unmoderated).
    Phase 2: Synthesis of the transcript into a final report.
    """
    def __init__(self, llm_client: LLMClient, personas: List[str], rounds: int = 2):
        self.llm = llm_client
        self.personas = personas
        self.rounds = rounds

    def _create_agent_prompt(self, persona: str, problem: str, transcript: str) -> str:
        """Creates the prompt for a debater agent."""
        return f"""You are a debater with the following persona: {persona}
Work with the other debaters to find a solution to the following problem.
This is the current transcript of the dialogue. Please generate your next statement.
Keep your response concise and relevant to your persona.

Problem: {problem}

Transcript:
{transcript}
Your statement: """

    def _create_synthesis_prompt(self, problem: str, transcript: str) -> str:
        """Creates the prompt for the final digest."""
        return f"""You are a skilled analyst who specializes in analyzing expert debates and summarizing their key points.
Carefully read the problem and the debate transcript below, and generate a "Debate Digest" that includes the following two elements:

1.  **Integrated Final Conclusion:** Synthesize and summarize a single, final conclusion that objectively reflects the entire discussion.
2.  **Summary of Key Issues and Perspectives:** To clarify the dynamics of the debate, summarize the main points of conflict and the core arguments of each persona in 2-3 sentences.

Do not add your own opinions; base your output solely on the provided debate.

Problem: {problem}

Debate Transcript:
---
{transcript}
---

### Debate Digest

#### Integrated Final Conclusion
(Describe the conclusion here)

#### Summary of Key Issues and Perspectives
(Describe the summary of each perspective here)
"""

    def run(self, problem: str) -> Dict[str, Any]:
        """Runs the multi-agent debate and synthesis."""
        print(f"Problem: {problem}")
        print(f"Participants: {', '.join(self.personas)}")
        print(f"Rounds: {self.rounds}")
        
        transcript = "Dialogue Start\n"
        
        # Phase 1: Roundtable Debate
        for r in range(self.rounds):
            print(f"\n--- Round {r+1}/{self.rounds} ---")
            for i, persona in enumerate(self.personas):
                print(f"[Agent {i+1}: {persona}] is thinking...")
                
                prompt = self._create_agent_prompt(persona, problem, transcript)
                response = self.llm.generate(prompt)
                
                # Update transcript
                entry = f"\n[Agent {i+1} ({persona})]:\n{response}\n"
                transcript += entry
                print(f"-> {response[:100]}...") # Print preview

        # Phase 2: Synthesis
        print("\n--- Generating Debate Digest ---")
        synthesis_prompt = self._create_synthesis_prompt(problem, transcript)
        # Use lower temperature for factual synthesis
        final_digest = self.llm.generate(synthesis_prompt, temperature=0.2)

        return {
            "final_output": final_digest,
            "details": {
                "transcript": transcript,
                "personas": self.personas
            }
        }

# --- Main Entry Point ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Standard Multi-Agent CoT (MACoT)")
    
    # API Arguments
    parser.add_argument("--api_base", type=str, default="http://localhost:1234/v1", help="Base URL for LLM API")
    parser.add_argument("--api_key", type=str, default="lm-studio", help="API Key")
    parser.add_argument("--model", type=str, default="gemma-3-12b-it", help="Model name")
    
    # Task Arguments
    parser.add_argument("--problem", type=str, default="Should Japan implement a carbon tax by 2027?", help="The problem to discuss")
    parser.add_argument("--rounds", type=int, default=2, help="Number of debate rounds (cycles through all agents)")
    parser.add_argument("--personas", type=str, default="Practitioner,Skeptic,Ethicist,Domain Expert", help="Comma-separated list of agent personas")

    args = parser.parse_args()

    # Parse personas
    persona_list = [p.strip() for p in args.personas.split(",") if p.strip()]

    # Initialize Client
    client = LLMClient(
        base_url=args.api_base, 
        api_key=args.api_key, 
        model_name=args.model
    )

    # Initialize Architecture
    macot_engine = StandardMACoT(
        llm_client=client, 
        personas=persona_list, 
        rounds=args.rounds
    )

    # Run
    result = macot_engine.run(args.problem)

    print("\n" + "="*50)
    print("--- Debate Digest ---")
    print(result["final_output"])
    print("="*50)