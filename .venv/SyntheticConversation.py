import google.generativeai as genai
import json
import random
import os
import time
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
try:
    api_key = os.environ["GOOGLE_API_KEY"]
    genai.configure(api_key=api_key)
except KeyError:
    print("ERROR: GOOGLE_API_KEY environment variable not set.")
    print("Please create a .env file and add your API key to it.")
    exit()


# --- 1. Define the Core Data Schema and Labels ---

SCHEMA = {
  "conversation_id": "string",
  "turn_id": "integer",
  "speaker": "'user' or 'ai'",
  "text": "The utterance from the speaker.",
  "phase": "'Exploration', 'Planning', 'Check-in', or 'Reflection'",
  "intent": "A specific label describing the purpose of the utterance.",
  "emotional_tone": "A label for the user's emotion (or 'neutral' for the AI)."
}

INTENT_LABELS = {
    "Exploration": [
        "open_ended_question", "initial_goal_statement", "clarify_and_reflect",
        "express_anxiety_overwhelm", "explore_values", "connect_goal_to_value",
        "summarize_and_validate", "express_guilt_spending"
    ],
    "Planning": [
        "propose_planning", "agree_to_plan", "present_compliant_options",
        "express_confusion_or_preference", "stress_test_risk_emotionally",
        "realize_emotional_risk_tolerance", "co_create_first_step", "ask_for_clarification"
    ],
    "Check-in": [
        "proactive_reassurance", "express_anxiety_panic", "validate_feeling_and_normalize",
        "ask_for_action_guidance", "reframe_inaction_as_action", "express_relief_understanding",
        "report_progress"
    ],
    "Reflection": [
        "open_reflection_prompt", "describe_setback", "validate_and_normalize_setback",
        "express_frustration_disappointment", "promote_self_compassion",
        "shift_to_learning_mindset", "identify_learnings_together", "celebrate_success"
    ]
}

EMOTIONAL_TONE_LABELS = [
    "anxious", "optimistic", "frustrated", "confused", "relieved",
    "neutral", "happy", "guilty", "scared", "disappointed"
]


# --- 2. Develop Therapeutic Conversation Playbooks ---

PLAYBOOKS = {
    "Exploration": {
        "description": "The user is new and anxious about starting. The AI needs to understand their core values and motivations behind wanting to invest.",
        "intent_flow": [
            ("ai", "open_ended_question"), ("user", "initial_goal_statement"),
            ("ai", "clarify_and_reflect"), ("user", "express_anxiety_overwhelm"),
            ("ai", "explore_values"), ("user", "connect_goal_to_value"),
            ("ai", "summarize_and_validate")
        ]
    },
    "Planning_Risk_Averse": {
        "description": "The user is afraid of losing money. The AI must help them create a plan that aligns with their emotional risk tolerance, not just a questionnaire score.",
        "intent_flow": [
            ("ai", "propose_planning"), ("user", "agree_to_plan"),
            ("ai", "present_compliant_options"), ("user", "express_confusion_or_preference"),
            ("ai", "stress_test_risk_emotionally"), ("user", "realize_emotional_risk_tolerance"),
            ("ai", "co_create_first_step")
        ]
    },
    "Check_in_Volatility": {
        "description": "The market is down 20%, and the user is panicking and wants to sell.",
        "intent_flow": [
            ("ai", "proactive_reassurance"), ("user", "express_anxiety_panic"),
            ("ai", "validate_feeling_and_normalize"), ("user", "ask_for_action_guidance"),
            ("ai", "reframe_inaction_as_action"), ("user", "express_relief_understanding")
        ]
    },
    "Reflection_Setback": {
        "description": "The user failed to stick to their savings plan for the month and feels frustrated.",
        "intent_flow": [
            ("ai", "open_reflection_prompt"), ("user", "describe_setback"),
            ("ai", "validate_and_normalize_setback"), ("user", "express_frustration_disappointment"),
            ("ai", "promote_self_compassion"), ("user", "shift_to_learning_mindset"),
            ("ai", "identify_learnings_together")
        ]
    }
}


# --- 3. Define User Personas/Scenarios ---

SCENARIOS = [
    "A 28-year-old software developer who earns a good salary but feels guilty about their 'fun money' spending and has analysis paralysis about investing.",
    "A 55-year-old teacher who is risk-averse, close to retirement, and terrified of market volatility after the 2008 crisis.",
    "A 35-year-old freelance artist whose income is unpredictable and who feels overwhelmed by the complexity of financial planning.",
    "A 42-year-old doctor who is confident but impatient, wanting to see aggressive growth and getting frustrated during market downturns."
]


# --- 4. The Generation Function ---

def generate_conversation(conversation_id, scenario, playbook_name, playbook):
    """
    Generates a single, fully-labeled conversation using the Gemini model.
    """
    print(f"Generating Conversation #{conversation_id}: Scenario='{scenario[:40]}...', Playbook='{playbook_name}'")

    prompt = f"""
    You are a highly advanced conversation simulator for training an empathetic AI financial co-pilot.
    Your task is to generate a complete, realistic, and therapeutically sound conversation based on the provided scenario and playbook.

    **INSTRUCTIONS:**
    1.  Generate a conversation following the exact sequence of speakers and intents in the 'PLAYBOOK'.
    2.  The 'user' persona should be consistent with the 'SCENARIO'.
    3.  The 'ai' must be empathetic, supportive, and never give specific financial advice. It should guide and reflect, not direct.
    4.  For EACH turn of the conversation, you MUST output a single, valid JSON object.
    5.  The entire output should be a list of JSON objects, one for each turn, separated by newlines.
    6.  Ensure all labels for 'phase', 'intent', and 'emotional_tone' are chosen ONLY from the provided lists.

    **DATA SCHEMA (for each JSON object):**
    {json.dumps(SCHEMA, indent=4)}

    **ALLOWED LABELS:**
    -   **Phases:** {list(INTENT_LABELS.keys())}
    -   **Intents:** {json.dumps(INTENT_LABELS, indent=4)}
    -   **Emotional Tones:** {EMOTIONAL_TONE_LABELS}

    ---
    **SCENARIO:**
    {scenario}

    **PLAYBOOK:**
    -   **Name:** {playbook_name}
    -   **Description:** {playbook['description']}
    -   **Intent Flow:** {playbook['intent_flow']}
    ---

    Now, generate the full conversation as a sequence of JSON objects, one per line.
    """

    try:
        # *** THIS IS THE CORRECTED LINE ***
        model = genai.GenerativeModel('gemini-1.5-pro-latest')
        
        response = model.generate_content(prompt)
        
        cleaned_response = response.text.strip().replace('```json', '').replace('```', '').strip()
        
        conversation_turns = []
        for line in cleaned_response.splitlines():
            if line.strip():
                try:
                    turn = json.loads(line)
                    turn['conversation_id'] = f"conv_{conversation_id}"
                    conversation_turns.append(turn)
                except json.JSONDecodeError:
                    print(f"  - WARNING: Skipping invalid JSON line: {line}")
                    continue
        return conversation_turns

    except Exception as e:
        print(f"  - ERROR: An error occurred with the API call: {e}")
        return None


# --- 5. Main Generation Loop ---

def main():
    """
    Main function to run the dataset generation process.
    """
    num_conversations_to_generate = 10
    output_file = "synthetic_conversations.jsonl"
    
    print(f"Starting synthetic dataset generation for {num_conversations_to_generate} conversations.")
    
    full_dataset = []
    
    for i in range(num_conversations_to_generate):
        scenario = random.choice(SCENARIOS)
        playbook_name, playbook_data = random.choice(list(PLAYBOOKS.items()))
        
        conversation = generate_conversation(i + 1, scenario, playbook_name, playbook_data)
        
        if conversation:
            full_dataset.extend(conversation)
            print(f"  -> Successfully generated and parsed {len(conversation)} turns.")
        else:
            print(f"  -> Failed to generate conversation #{i+1}.")
            
        time.sleep(2)

    try:
        with open(output_file, "w") as f:
            for entry in full_dataset:
                f.write(json.dumps(entry) + "\n")
        print(f"\nSuccessfully generated {len(full_dataset)} turns across {num_conversations_to_generate} conversations.")
        print(f"Dataset saved to '{output_file}'")
    except IOError as e:
        print(f"\nERROR: Could not write to file '{output_file}': {e}")


if __name__ == "__main__":
    main()
