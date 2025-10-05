"""
Email Processing Orchestrator using LangGraph.
Coordinates between email parser and tone stylist agents.
"""
import os
from typing import Dict, List, TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableLambda

# Load environment variables
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found in environment variables")

print("Initializing agents...")  # Debug output
from agents.input_parser_agent import InputParserAgent
from agents.tone_stylist_agent import ToneStylistAgent

# Initialize agents
parser_agent = InputParserAgent()
stylist_agent = ToneStylistAgent()
print("Agents initialized successfully")

class EmailState(TypedDict):
    """State for the email processing workflow."""
    email_content: str       # Original email text
    desired_tone: str       # Target tone for reformatting
    parsed_components: Dict  # Analysis results from parser
    formatted_email: Dict   # Reformatted email from stylist
    next: str              # Next node to execute
    errors: List[str]      # Error tracking

def create_workflow() -> StateGraph:
    """
    Create an email processing workflow that:
    1. Analyzes email content
    2. Reformats to desired tone
    3. Returns processed results
    """
    # Create the workflow graph
    workflow = StateGraph(EmailState)
    
    # 1. Parse Email Node
    def parse_email(state: EmailState) -> EmailState:
        """Analyze email content using InputParserAgent."""
        try:
            # Get analysis from parser agent
            analysis = parser_agent.get_answer(
                state["email_content"]
            )
            
            # Ensure we have a dictionary result
            if isinstance(analysis, str):
                analysis = {"result": analysis}
            elif not isinstance(analysis, dict):
                analysis = {"result": str(analysis)}
            
            # Store results
            state["parsed_components"] = analysis
            return state
            
        except Exception as e:
            state["errors"].append(f"Parsing error: {str(e)}")
            state["next"] = "end"
            return state
    
    # 2. Format Email Node
    def format_email(state: EmailState) -> EmailState:
        """Reformat email using ToneStylistAgent."""
        try:
            # Get formatting from stylist agent
            formatted = stylist_agent.format_email(
                email_content=state["email_content"],
                desired_tone=state["desired_tone"],
                key_points=state["parsed_components"].get("key_points", [])
            )
            
            # Store results
            state["formatted_email"] = formatted
            state["next"] = "end"
            return state
            
        except Exception as e:
            state["errors"].append(f"Formatting error: {str(e)}")
            state["next"] = "end"
            return state
    
    # Add nodes to the graph
    workflow.add_node("parse_email", RunnableLambda(parse_email))
    workflow.add_node("format_email", RunnableLambda(format_email))
    
    # Define the edges
    workflow.add_edge("parse_email", "format_email")
    workflow.add_edge("format_email", END)
    
    # Set the entry point
    workflow.set_entry_point("parse_email")
    
    return workflow

def process_email(email_content: str, desired_tone: str = "formal") -> Dict:
    """
    Process an email through the orchestrated workflow.
    
    Args:
        email_content: The email text to process
        desired_tone: The desired tone for reformatting
        
    Returns:
        Dict containing analysis and reformatted email
    """
    # Initialize the workflow
    workflow = create_workflow()
    
    # Create initial state
    initial_state = EmailState(
        email_content=email_content,
        desired_tone=desired_tone,
        parsed_components={},
        formatted_email={},
        next="parse_email",
        errors=[]
    )
    
    # Run the workflow
    result = workflow.compile().invoke(initial_state)
    
    # Return formatted results
    return {
        "original_email": email_content,
        "analysis": result["parsed_components"],
        "formatted_email": result["formatted_email"],
        "applied_tone": desired_tone,
        "errors": result["errors"]
    }

if __name__ == "__main__":
    # Test email
    test_email = """
    Hey there,
    
    Just following up on the project proposal I sent last week.
    Haven't heard back and it's kind of urgent - we need to make a decision by Friday.
    Let me know what you think when you can.
    
    Thanks,
    Alex
    """
    
    # Process with different tones
    for tone in ["formal", "friendly", "assertive"]:
        print(f"\nProcessing email with {tone.upper()} tone:")
        print("=" * 60)
        
        result = process_email(test_email, tone)
        
        print("\nAnalysis Results:")
        print("-" * 30)
        analysis = result.get("analysis", {})
        if isinstance(analysis, dict):
            for key, value in analysis.items():
                if isinstance(value, list):
                    print(f"\n{key.title()}:")
                    for item in value:
                        print(f"  - {item}")
                else:
                    print(f"\n{key.title()}: {value}")
        else:
            print(analysis)
        
        print("\nFormatted Email:")
        print("-" * 30)
        formatted = result.get("formatted_email", {})
        if isinstance(formatted, dict):
            if "output" in formatted:
                print(formatted["output"])
            else:
                print("No formatted output available")
        else:
            print(formatted)
        
        if result["errors"]:
            print("\nErrors encountered:")
            print("-" * 30)
            for error in result["errors"]:
                print(f"- {error}")
        
        print("=" * 60)
