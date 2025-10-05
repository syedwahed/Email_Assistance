"""
Tone Stylist Agent using LangChain framework.
This agent reformats emails to different tones (formal, friendly, assertive).
"""
from typing import Dict, List, Optional, Literal
from pydantic import BaseModel, Field
from langchain.tools import StructuredTool
from langchain.agents import AgentExecutor
from langchain.agents.openai_functions_agent.base import OpenAIFunctionsAgent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typing_extensions import TypedDict

class EmailStyle(BaseModel):
    """Schema for email style formatting parameters."""
    tone: Literal["formal", "friendly", "assertive"] = Field(
        description="The desired tone for the email",
        default="formal"
    )
    original_content: str = Field(
        description="The original email content to reformat"
    )
    key_points_to_maintain: List[str] = Field(
        description="Important points that must be preserved in the reformatting",
        default_factory=list
    )

class FormattedEmail(BaseModel):
    """Model for the formatted email output."""
    formatted_content: str = Field(description="The reformatted email content")
    tone_used: str = Field(description="The tone used in formatting")
    preserved_points: List[str] = Field(
        description="Key points that were preserved in the formatting",
        default_factory=list
    )

class ToneStylistAgent:
    """Agent that reformats emails to different tones."""
    
    def __init__(self) -> None:
        """Initialize the ToneStylist agent."""
        load_dotenv()
        
        # Initialize the LLM
        self.llm = ChatOpenAI(model="gpt-3.5-turbo")
        
        # Define the formatting tools
        self.tools = [
            StructuredTool.from_function(
                func=self.format_email_tone,
                name="format_email_tone",
                description="Reformats an email to a specified tone while maintaining key points",
                args_schema=EmailStyle
            )
        ]
        
        # Create the prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert email tone stylist that helps reformat emails to different tones.
            
            When you receive an email to reformat:
            1. First analyze the original email content carefully
            2. Note the desired tone (formal, friendly, or assertive)
            3. Identify the key points that must be maintained
            4. Use the format_email_tone tool with these parameters:
               - tone: the requested tone
               - original_content: the complete email text
               - key_points_to_maintain: list of points to preserve
            5. Review the formatted result to ensure it meets the requirements
            
            Always use the format_email_tone tool to handle the actual reformatting.
            Do not try to rewrite the email yourself - use the tool."""),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # Create the agent
        self.agent = OpenAIFunctionsAgent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        # Create the agent executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True
        )

    def format_email_tone(
        self,
        tone: str = "formal",
        original_content: str = "",
        key_points_to_maintain: Optional[List[str]] = None
    ) -> Dict:
        """
        Reformats an email to a specified tone while maintaining key points.
        
        Args:
            tone: The desired tone (formal, friendly, assertive)
            original_content: The original email content
            key_points_to_maintain: List of key points to preserve
            
        Returns:
            Dict containing the formatted email content and metadata
        """
        if key_points_to_maintain is None:
            key_points_to_maintain = []
        style_prompt = f"""
        Reformat the following email to a {tone} tone while maintaining these key points: {key_points_to_maintain}

        Original Email:
        {original_content}

        Guidelines for {tone} tone:
        {'- Use formal language and professional structure\n- Maintain appropriate distance\n- Include proper salutations and closings' if tone == 'formal' else
         '- Use warm and approachable language\n- Show empathy and understanding\n- Make personal connections while staying professional' if tone == 'friendly' else
         '- Be clear and direct\n- Use confident language\n- State requests and expectations clearly\n- Maintain professionalism'}

        Rewrite the email maintaining the key points but adjusting the tone accordingly.
        """
        
        # Get the formatted content from LLM
        response = self.llm.invoke(style_prompt)
        
        # Create and return the formatted email
        formatted = FormattedEmail(
            formatted_content=response.content,
            tone_used=tone,
            preserved_points=key_points_to_maintain
        )
        
        return formatted.model_dump()

    def format_email(self, email_content: str, desired_tone: str, key_points: List[str]) -> Dict:
        """
        Format an email using the agent.
        
        Args:
            email_content: The original email content
            desired_tone: The desired tone for reformatting
            key_points: List of key points to maintain
            
        Returns:
            Dict containing the formatted email and analysis
        """
        # Let the agent handle the formatting using its tools
        result = self.agent_executor.invoke({
            "input": f"""Please reformat this email to a {desired_tone} tone.
            
            Original Email:
            {email_content}
            
            The email should:
            1. Maintain these key points: {key_points}
            2. Use a {desired_tone} tone throughout
            3. Keep the core message intact
            4. Follow proper email structure
            
            Use the format_email_tone tool with the appropriate parameters to reformat this email."""
        })
        
        return result

# Example usage
if __name__ == "__main__":
    # Test email content
    test_email = """
    Hey there,
    
    Just wanted to check if you got my last email about the project deadline.
    It's been a week and I really need your input to move forward.
    Could you please take a look when you get a chance?
    
    Thanks,
    Alex
    """
    
    # Key points to maintain
    key_points = [
        "Follow-up on previous email",
        "Need input for project",
        "One week has passed",
        "Blocking progress"
    ]
    
    # Create and use the agent
    agent = ToneStylistAgent()
    
    # Try different tones
    for tone in ["formal", "friendly", "assertive"]:
        print(f"\nFormatting email in {tone.upper()} tone:")
        print("=" * 50)
        result = agent.format_email(test_email, tone, key_points)
        print(result["output"])
        print("-" * 50)