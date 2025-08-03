#!/usr/bin/env python3
"""
Conversational Chatbot using Qwen2.5-3B-Instruct with LangChain Memory
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from typing import Optional, List, Any
import warnings
warnings.filterwarnings("ignore")

class QwenLLM(LLM):
    """Custom LangChain LLM wrapper for Qwen2.5-3B-Instruct"""
    
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    pipeline: Any = None
    max_new_tokens: int = 512
    temperature: float = 0.7
    do_sample: bool = True
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the Qwen model and tokenizer"""
        print(f"Loading {self.model_name} from HuggingFace...")
        
        # Load tokenizer and model following official Qwen2.5 format
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",  # Use "auto" as recommended by Qwen
            device_map="auto"
        )
        
        # Create a simple wrapper to hold both model and tokenizer
        class ModelWrapper:
            def __init__(self, model, tokenizer):
                self.model = model
                self.tokenizer = tokenizer
        
        self.pipeline = ModelWrapper(model, tokenizer)
        
        print("Model loaded successfully!")
    
    @property
    def _llm_type(self) -> str:
        return "qwen"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Generate response using the Qwen model"""
        
        # Create messages in the correct format for Qwen2.5
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        
        # Apply chat template using tokenizer
        text = self.pipeline.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize the formatted text
        model_inputs = self.pipeline.tokenizer([text], return_tensors="pt").to(self.pipeline.model.device)
        
        # Generate response
        generated_ids = self.pipeline.model.generate(
            **model_inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.do_sample,
            pad_token_id=self.pipeline.tokenizer.eos_token_id,
            **kwargs
        )
        
        # Extract only the new tokens (response)
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        # Decode the response
        response = self.pipeline.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return response.strip()

class ConversationalChatbot:
    """Main chatbot class with LangChain memory integration"""
    
    def __init__(self, memory_window_size: int = 10):
        """
        Initialize the chatbot with Qwen model and LangChain memory
        
        Args:
            memory_window_size: Number of conversation turns to remember
        """
        print("Initializing Conversational Chatbot...")
        
        # Initialize the custom Qwen LLM
        self.llm = QwenLLM()
        
        # Initialize LangChain memory with sliding window
        self.memory = ConversationBufferWindowMemory(
            k=memory_window_size,  # Remember last k interactions
            return_messages=True,   # Return as message objects
            memory_key="chat_history"
        )
        
        print(f"Chatbot initialized with memory window of {memory_window_size} turns")
    
    def _format_prompt_with_history(self, user_input: str) -> str:
        """Format the prompt including conversation history for Qwen2.5"""
        
        # Get conversation history
        history = self.memory.chat_memory.messages
        
        # Build messages in Qwen2.5 format
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."}
        ]
        
        # Add conversation history
        for message in history:
            if isinstance(message, HumanMessage):
                messages.append({"role": "user", "content": message.content})
            elif isinstance(message, AIMessage):
                messages.append({"role": "assistant", "content": message.content})
        
        # Add current user input
        messages.append({"role": "user", "content": user_input})
        
        return messages
    
    def chat(self, user_input: str) -> str:
        """
        Process user input and generate response with memory
        
        Args:
            user_input: User's message
            
        Returns:
            Bot's response
        """
        try:
            # Get messages with conversation history in Qwen2.5 format
            messages = self._format_prompt_with_history(user_input)
            
            # Apply chat template
            text = self.llm.pipeline.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # Tokenize
            model_inputs = self.llm.pipeline.tokenizer([text], return_tensors="pt").to(self.llm.pipeline.model.device)
            
            # Generate response
            generated_ids = self.llm.pipeline.model.generate(
                **model_inputs,
                max_new_tokens=self.llm.max_new_tokens,
                temperature=self.llm.temperature,
                do_sample=self.llm.do_sample,
                pad_token_id=self.llm.pipeline.tokenizer.eos_token_id
            )
            
            # Extract only the new tokens (response)
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]
            
            # Decode the response
            response = self.llm.pipeline.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            
            # Save interaction to memory
            self.memory.chat_memory.add_user_message(user_input)
            self.memory.chat_memory.add_ai_message(response)
            
            return response
            
        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            print(error_msg)
            return "I apologize, but I encountered an error. Please try again."
    
    def get_memory_summary(self) -> str:
        """Get a summary of current conversation memory"""
        messages = self.memory.chat_memory.messages
        if not messages:
            return "No conversation history"
        
        summary = f"Conversation history ({len(messages)} messages):\n"
        for i, message in enumerate(messages[-10:], 1):  # Show last 10 messages
            role = "Human" if isinstance(message, HumanMessage) else "Assistant"
            content = message.content[:100] + "..." if len(message.content) > 100 else message.content
            summary += f"{i}. {role}: {content}\n"
        
        return summary
    
    def clear_memory(self):
        """Clear the conversation memory"""
        self.memory.clear()
        print("Conversation memory cleared.")

def main():
    """Main function to run the interactive chatbot"""
    print("=" * 60)
    print("🤖 Qwen2.5-3B Conversational Chatbot with LangChain Memory")
    print("=" * 60)
    print("Initializing chatbot... This may take a few minutes on first run.")
    print()
    
    # Initialize chatbot with memory window of 10 turns
    chatbot = ConversationalChatbot(memory_window_size=10)
    
    print("\n" + "=" * 60)
    print("Chatbot ready! Type your messages below.")
    print("Commands:")
    print("  - 'quit' or 'exit': End conversation")
    print("  - 'memory': Show conversation history")
    print("  - 'clear': Clear conversation memory")
    print("=" * 60)
    print()
    
    # Interactive chat loop
    while True:
        try:
            # Get user input
            user_input = input("You: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye! Thanks for chatting!")
                break
            elif user_input.lower() == 'memory':
                print("\n" + chatbot.get_memory_summary())
                continue
            elif user_input.lower() == 'clear':
                chatbot.clear_memory()
                continue
            elif not user_input:
                continue
            
            # Generate and display response
            print("Bot: ", end="", flush=True)
            response = chatbot.chat(user_input)
            print(response)
            print()
            
        except KeyboardInterrupt:
            print("\n👋 Chat interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue

if __name__ == "__main__":
    # Installation instructions
    print("Required packages:")
    print("pip install torch transformers langchain huggingface_hub accelerate")
    print("\nIf you have CUDA available:")
    print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print("\n" + "="*60)
    
    main()