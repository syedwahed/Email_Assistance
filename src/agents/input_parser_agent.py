"""
Input Parser Agent using LangChain's agentic framework.
Analyzes and extracts components from email content.
"""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from langchain.tools import StructuredTool
from langchain.agents import AgentExecutor
from langchain.agents.openai_functions_agent.base import OpenAIFunctionsAgent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

class EmailInput(BaseModel):
    """Schema for email input to analyze."""
    content: str = Field(description="The email content to analyze")
    analysis_aspects: List[str] = Field(
        description="Specific aspects to analyze (e.g., intent, tone, key points)",
        default=["intent", "recipient_type", "tone", "constraints", "key_points"]
    )

class EmailComponents(BaseModel):
    """Model for extracted email components."""
    intent: str = Field(description="The main purpose or goal of the email")
    recipient_type: str = Field(description="The type of recipient (e.g., professional, personal, customer service)")
    tone: str = Field(description="The tone of the email (e.g., formal, informal, friendly, urgent)")
    constraints: List[str] = Field(description="Any specific constraints or requirements mentioned", default_factory=list)
    key_points: List[str] = Field(description="Main points or requests in the email", default_factory=list)

class InputParserAgent:
    """Agent for parsing and analyzing email content using LangChain framework."""
    
    def __init__(self) -> None:
        """Initialize the InputParser agent with LangChain components."""
        load_dotenv()
        
        # Initialize the LLM
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Define the analysis tools
        self.tools = [
            StructuredTool.from_function(
                func=self.analyze_email_content,
                name="analyze_email_content",
                description="Analyzes email content to extract components like intent, tone, and key points",
                args_schema=EmailInput
            )
        ]
        
        # Create the prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert email analyst that provides detailed analysis of email components.
            
            When analyzing an email:
            1. Use the analyze_email_content tool with both the email content and all analysis aspects
            2. Review the analysis to ensure all components are identified:
               - Intent: Clear purpose and objective of the email
               - Recipient Type: Professional, personal, or other relationship context
               - Tone: Writing style and emotional tone
               - Constraints: All deadlines and requirements
               - Key Points: Main action items and important information
            3. Present the analysis in a structured format with all components
            4. For each missing component, call the tool again to get complete analysis
            
            Always ensure all five components are analyzed and included in the result."""),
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
    
    def analyze_email_content(
        self,
        content: str,
        analysis_aspects: Optional[List[str]] = None
    ) -> Dict:
        """
        Analyzes email content to extract specified components.
        
        Args:
            content: The email content to analyze
            analysis_aspects: List of aspects to analyze (defaults to all)
            
        Returns:
            Dict containing the analysis results
        """
        # Prepare the analysis prompt with very specific output formatting requirements
        prompt = """Please analyze this email content and provide a structured analysis with these exact headings:

        Intent: [State the clear purpose and objective of the email]
        Recipient Type: [Specify relationship context - professional, personal, etc.]
        Tone: [Describe the writing style and emotional tone]
        Constraints: [List all deadlines and requirements, one per line starting with -]
        Key Points: [List all important points and requests, one per line starting with -]

        Ensure each component is on a new line with the exact heading specified above.
        Use bullet points starting with - for lists.

        Email Content:
        {content}
        """
        
        if not analysis_aspects:
            analysis_aspects = ["intent", "recipient_type", "tone", "constraints", "key_points"]
        
        # Get analysis from ChatOpenAI
        response = self.llm.invoke(prompt.format(content=content))
        
        # Parse the response into structured output
        result = {
            aspect: "" for aspect in analysis_aspects
        }
        
        # Special handling for list fields
        if "key_points" in analysis_aspects:
            result["key_points"] = []
        if "constraints" in analysis_aspects:
            result["constraints"] = []
            
        # Extract components from response
        response_text = response.content
        current_section = None
        
        for line in response_text.split('\n'):
            line = line.strip()
            if not line:
                continue
                
            # Check for section headers
            if line.startswith('Intent:'):
                current_section = 'intent'
                result['intent'] = line.replace('Intent:', '').strip()
            elif line.startswith('Recipient Type:'):
                current_section = 'recipient_type'
                result['recipient_type'] = line.replace('Recipient Type:', '').strip()
            elif line.startswith('Tone:'):
                current_section = 'tone'
                result['tone'] = line.replace('Tone:', '').strip()
            elif line.startswith('Constraints:'):
                current_section = 'constraints'
            elif line.startswith('Key Points:'):
                current_section = 'key_points'
            # Handle list items
            elif line.startswith('-'):
                item = line[1:].strip()
                if item:
                    if current_section == 'key_points':
                        result['key_points'].append(item)
                    elif current_section == 'constraints':
                        result['constraints'].append(item)
                        
        return result
    
    def run(self, email_content: str, analysis_aspects: Optional[List[str]] = None) -> Dict:
        """
        Run the email analysis pipeline with the provided content.
        
        Args:
            email_content: The email content to analyze
            analysis_aspects: Optional list of specific aspects to analyze
            
        Returns:
            Dict containing the analysis results
        """
        return self.agent_executor.invoke(
            {
                "input": f"Analyze this email content: {email_content}"
            }
        )
    
    def get_answer(self, email_content: str) -> Dict:
        """
        Alias for run() method - maintains compatibility with existing code.
        
        Args:
            email_content: The email content to analyze
            
        Returns:
            Dict containing the analysis results
        """
        return self.run(email_content)

def main():
    # Sample email for testing
    test_email = """
    Subject: Project Timeline Update Request
    
    Hi Sarah,
    
    I hope you're doing well. I'm reaching out regarding the Q4 marketing campaign timeline.
    
    Could you please:
    1. Send me the updated project milestones by Friday
    2. Schedule a brief team sync for next week
    3. Review the draft content I shared yesterday
    
    The client is expecting an update by end of next week, so we need to move quickly on this.
    
    Thanks for your help!
    Best regards,
    John
    """
    
    try:
        # Initialize the agent
        print("Initializing Input Parser Agent...")
        parser = InputParserAgent()
        
        # Run the analysis
        print("\nAnalyzing email content...")
        result = parser.run(test_email)
        
        # Print the results in a formatted way
        print("\nAnalysis Results:")
        print("=" * 50)
        if isinstance(result, dict):
            for key, value in result.items():
                print(f"\n{key.upper()}:")
                print("-" * 30)
                if isinstance(value, list):
                    for item in value:
                        print(f"- {item}")
                else:
                    print(value)
        else:
            print(result)
            
    except Exception as e:
        print(f"\nError occurred: {str(e)}")

if __name__ == "__main__":
    main()