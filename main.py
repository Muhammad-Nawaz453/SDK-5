import os
import random
import requests
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionToolParam

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_BASE_URL = os.getenv("GEMINI_API_BASE_URL")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")

# Initialize OpenAI client
client = OpenAI(api_key=GEMINI_API_KEY, base_url=GEMINI_API_BASE_URL)

# --- Tool 1: Math Function ---
def add(a: float, b: float) -> str:
    """Returns the sum of two numbers."""
    return f"The sum of {a} and {b} is {a + b}."

# --- Tool 2: Weather Function ---
def get_weather(city: str) -> str:
    """Returns temperature for a city (real API if key provided, else mock)."""
    if WEATHER_API_KEY:
        try:
            url = f"http://api.weatherapi.com/v1/current.json?key={WEATHER_API_KEY}&q={city}"
            response = requests.get(url)
            data = response.json()
            temp = data["current"]["temp_c"]
            return f"The temperature in {city} is {temp}°C."
        except Exception as e:
            return f"Could not fetch weather: {e}"
    temp = random.randint(15, 40)
    return f"The temperature in {city} is {temp}°C."

# --- Register Tools ---
tools = [
    ChatCompletionToolParam(
        type="function",
        function={
            "name": "add",
            "description": "Add two numbers together.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "First number"},
                    "b": {"type": "number", "description": "Second number"}
                },
                "required": ["a", "b"]
            }
        }
    ),
    ChatCompletionToolParam(
        type="function",
        function={
            "name": "get_weather",
            "description": "Fetch weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
        }
    )
]

# --- Tool Dispatcher ---
def call_tool(tool_call):
    if tool_call.function.name == "add":
        args = tool_call.function.arguments
        return add(args["a"], args["b"])
    elif tool_call.function.name == "get_weather":
        args = tool_call.function.arguments
        return get_weather(args["city"])
    return "Unknown tool"

# --- Agent ---
def ask_agent(question: str) -> str:
    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",  # or gemini-pro
            messages=[
                {"role": "system", "content": "You are a helpful assistant that uses tools for math and weather."},
                {"role": "user", "content": question},
            ],
            tools=tools
        )

        message = response.choices[0].message

        # If the model decides to use a tool
        if message.tool_calls:
            tool_call = message.tool_calls[0]
            tool_result = call_tool(tool_call)

            # Send tool result back to the model
            follow_up = client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": question},
                    message,
                    {"role": "tool", "tool_call_id": tool_call.id, "content": tool_result},
                ]
            )
            return follow_up.choices[0].message["content"]

        return message["content"]

    except Exception as e:
        return f"Error: {e}"


# --- Main Loop ---
if __name__ == "__main__":
    print("Multi-Tool Agent is ready! Ask about math or weather.")
    for _ in range(3):
        q = input("\nYou: ")
        ans = ask_agent(q)
        print(f"Bot: {ans}")
