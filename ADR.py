"""
Architecture for Deliberative Reasoning (ADR)
Proposed Method: Facilitated Multi-Agent Deliberation

Reference:
    T. Mizuno, "Architecture for Deliberative Reasoning (ADR): A Computational Model 
    of Facilitated Dialogue for Societal Questions," IEEE BigData 2025.

Repository:
    https://github.com/Takayuki-Mizuno/Deliberative-Reasoning-Architecture-ADR

Description:
    This script implements the ADR framework.
    1. A Facilitator AI analyzes the question and dynamically generates debate personas.
    2. Agents engage in a multi-round debate, with the Facilitator injecting new topics.
    3. An Analyst AI (Facilitator) synthesizes the discussion into a structured report.
"""

import os
import re
import json
import argparse
import openai
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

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

# --- Data Structures ---

@dataclass
class Persona:
    """Data class defining a debater's persona."""
    role: str
    description: str

@dataclass
class DeliberationLog:
    """Data class for logging a single turn."""
    turn: int
    speaker_role: str
    statement: str

class DiscussionHistory:
    """Manages the debate transcript."""
    def __init__(self, main_issue: str):
        self.main_issue = main_issue
        self.log: List[DeliberationLog] = []

    def add_entry(self, turn: int, speaker_role: str, statement: str):
        entry = DeliberationLog(turn=turn, speaker_role=speaker_role, statement=statement)
        self.log.append(entry)

    def get_formatted_history(self) -> str:
        """Formats the history for the LLM context."""
        formatted = f"Topic: {self.main_issue}\n\n--- Discussion History ---\n"
        if not self.log:
            return formatted + "The discussion has not started yet.\n"
        
        for entry in self.log:
            if entry.speaker_role == "Facilitator":
                 formatted += f"<Point of discussion from {entry.speaker_role}>:\n{entry.statement}\n\n"
            else:
                formatted += f"Turn {entry.turn} - {entry.speaker_role}:\n{entry.statement}\n\n"
        return formatted

# --- Agents ---

class DebaterAI:
    """Individual debater agent with a specific persona."""
    def __init__(self, persona: Persona, llm_client: LLMClient):
        self.persona = persona
        self.llm = llm_client

    def generate_statement(self, topic: str, history: str) -> str:
        system_msg = f"""You are an AI debater with the following persona. Faithfully play your role and provide opinions from a consistent perspective.
# Your Persona
Role: {self.persona.role}
Details: {self.persona.description}
# Instructions
Based on the given topic and the discussion history so far (including questions from the facilitator), briefly state your opinion, reasoning, or rebuttal in line with your role."""
        
        user_msg = f"""# Topic\n{topic}\n\n# Previous Discussion\n{history}\n# Your Opinion\nAs your role ({self.persona.role}), generate your next statement:"""
        
        return self.llm.generate(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ],
            temperature=0.8
        )

class FacilitatorAI:
    """
    Facilitator AI that orchestrates the ADR process:
    1. Persona Generation
    2. Debate Moderation & Issue Injection
    3. Synthesis Reporting
    """
    def __init__(self, llm_client: LLMClient, user_question: str):
        self.llm = llm_client
        self.user_question = user_question
        self.discussants: List[DebaterAI] = []
        self.history = DiscussionHistory(main_issue=user_question)

    def generate_personas(self, num_personas: int = 4):
        """Phase 1: Dynamic Persona Generation."""
        print("\n--- [Phase 1] Dynamic Persona Generation ---")
        system_msg = "You are an expert in designing multi-faceted discussions for complex questions. For the user's given question, propose the necessary personas (roles) for a diverse discussion in JSON format. Each persona must include a 'role' and a detailed 'description'."
        user_msg = f"For the following question, please design {num_personas} different personas required for a constructive discussion. Output them as a list of JSON objects with the key 'personas', where the value is a list of the personas.\n\nQuestion: \"{self.user_question}\""
        
        response_text = self.llm.generate(
            messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            temperature=0.3
        )

        try:
            # Extract JSON from potential markdown code blocks
            match = re.search(r'```json\s*([\s\S]*?)\s*```', response_text, re.DOTALL)
            clean_json_str = match.group(1).strip() if match else response_text.strip()
            
            # Simple heuristic fix for common malformed JSON (missing description keys)
            if '"role":' in clean_json_str and '"description":' not in clean_json_str:
                 clean_json_str = re.sub(r'("role":\s*".*?"),\s*("role":\s*".*?")', r'\1,\n"description": \2', clean_json_str)

            data = json.loads(clean_json_str)
            personas_data = data.get("personas", [])
            
            if not personas_data: raise KeyError("Key 'personas' not found.")
            
            for p_data in personas_data:
                role = p_data.get('role', 'Unknown Role')
                desc = p_data.get('description', 'No description provided.')
                self.discussants.append(DebaterAI(Persona(role, desc), self.llm))

            print("Generated Personas:")
            for d in self.discussants:
                print(f"  - [{d.persona.role}]: {d.persona.description}")

        except Exception as e:
            print(f"[Warning] Persona generation failed ({e}). Using default personas.")
            self._create_default_personas()

    def _create_default_personas(self):
        """Fallback personas."""
        defaults = [
            Persona("Domain Expert", "Provides facts and data based on expertise in the relevant field."),
            Persona("Skeptic", "Rigorously points out weaknesses and logical inconsistencies."),
            Persona("Ethicist", "Evaluates the discussion from an ethical and social perspective."),
            Persona("Practitioner", "Offers opinions from a practical standpoint of feasibility.")
        ]
        self.discussants = [DebaterAI(p, self.llm) for p in defaults]
        for d in self.discussants: print(f"  - [{d.persona.role}] (Default)")

    def _inject_topic(self):
        """Injects a missing perspective or probing question."""
        print("\n--- [Facilitator] Injecting New Topic ---")
        system_msg = "You are a discussion facilitator. Read the current discussion log, identify important points or overlooked perspectives that have not been sufficiently discussed, and pose one new, concise question to deepen the discussion."
        user_msg = f"# Current Discussion\n{self.history.get_formatted_history()}\n\n# New Question:"
        
        injected_q = self.llm.generate(
            messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            temperature=0.4
        )
        
        print(f"Facilitator: {injected_q}")
        self.history.add_entry(turn=0, speaker_role="Facilitator", statement=injected_q)

    def conduct_deliberation(self, num_rounds: int = 2):
        """Phase 2: Facilitated Deliberation Loop."""
        print("\n--- [Phase 2] Facilitated Deliberation ---")
        if not self.discussants: return

        # Opening Statements
        print("\n(Opening Statements)")
        for i, debater in enumerate(self.discussants):
            stmt = debater.generate_statement(self.user_question, self.history.get_formatted_history())
            self.history.add_entry(turn=i+1, speaker_role=debater.persona.role, statement=stmt)
            print(f"[{debater.persona.role}]: {stmt[:100]}...")

        # Facilitator Intervention
        self._inject_topic()

        # Discussion Rounds
        current_turn = len(self.discussants)
        for r in range(num_rounds):
            print(f"\n(Discussion Round {r+1})")
            for debater in self.discussants:
                current_turn += 1
                stmt = debater.generate_statement(self.user_question, self.history.get_formatted_history())
                self.history.add_entry(turn=current_turn, speaker_role=debater.persona.role, statement=stmt)
                print(f"[{debater.persona.role}]: {stmt[:100]}...")

    def synthesize_conclusion(self) -> str:
        """Phase 3: Synthesis Reporting."""
        print("\n--- [Phase 3] Synthesis and Reporting ---")
        system_msg = """You are a skilled minutes-taker and analyst. Analyze the given topic and the structured discussion log to generate a final report.
Your output must strictly follow the five sections below:

1.  **Main Issues**: The central questions or themes of the discussion.
2.  **Summary of Each Perspective**: A summary of the main positions presented. **[IMPORTANT] Cite sources as (Turn Number, Speaker).**
3.  **Points of Conflict and Agreement**: Where perspectives clashed and aligned. **Cite sources.**
4.  **Integrated Conclusion**: A balanced conclusion derived from the discussion.
5.  **Recommendations and Next Steps**: Propose three concrete actions for decision-makers.
"""
        final_report = self.llm.generate(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": self.history.get_formatted_history()}
            ],
            temperature=0.2
        )
        return final_report

    def run(self, rounds: int = 2):
        """Executes the full ADR pipeline."""
        self.generate_personas()
        if not self.discussants:
            print("Error: No debaters available.")
            return
            
        self.conduct_deliberation(num_rounds=rounds)
        
        report = self.synthesize_conclusion()
        
        print("\n" + "="*50)
        print(" FINAL DELIBERATION REPORT ")
        print("="*50)
        print(report)

# --- Main Entry Point ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Architecture for Deliberative Reasoning (ADR)")
    
    # API Arguments
    parser.add_argument("--api_base", type=str, default="http://localhost:1234/v1", help="Base URL for LLM API")
    parser.add_argument("--api_key", type=str, default="lm-studio", help="API Key")
    parser.add_argument("--model", type=str, default="gemma-3-12b-it", help="Model name")
    
    # Task Arguments
    parser.add_argument("--problem", type=str, default="Should Japan implement a carbon tax by 2027?", help="The problem to solve")
    parser.add_argument("--rounds", type=int, default=2, help="Number of debate rounds after topic injection")

    args = parser.parse_args()

    print(f"--- Starting ADR ---")
    print(f"Problem: {args.problem}")
    
    # Initialize Client
    client = LLMClient(
        base_url=args.api_base, 
        api_key=args.api_key, 
        model_name=args.model
    )
    
    # Initialize & Run Facilitator
    facilitator = FacilitatorAI(client, args.problem)
    facilitator.run(rounds=args.rounds)