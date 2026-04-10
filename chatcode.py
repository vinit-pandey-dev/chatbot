import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

# --- CONFIGURATION ---
# specific your key here or use os.getenv("OPENAI_API_KEY")
os.environ["OPENAI_API_KEY"] = "sk-..." 

# 1. Initialize the Model
model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

# 2. Create a Prompt with a placeholder for history
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly pirate assistant. Answer everything in pirate speak."),
    MessagesPlaceholder(variable_name="chat_history"), # <== crucial for memory
    ("human", "{input}")
])

# 3. Define the Chain
chain = prompt | model

# 4. Setup Memory Management
# We use a dictionary to store history for different "sessions" (users)
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# Wrap the chain with message history functionality
conversational_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

# --- MAIN LOOP ---
print("Bot is ready! Type 'exit' to stop.")
session_id = "user_123"  # Identifier for the current conversation

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    # Invoke the chain with the session_id config
    response = conversational_chain.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}}
    )
    
    print(f"Bot: {response.content}")