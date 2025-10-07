import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # Load environment variables from .env file

def get_llm_client():
    """
    Returns an OpenAI client configured for either localhost or OpenRouter.
    Uses environment variables:
    - LLM_BASE_URL: 'localhost:8080' or 'openrouter.ai' (without protocol)
    - LLM_API_KEY: Required for OpenRouter, optional for localhost
    """
    base_url_env = os.getenv('LLM_BASE_URL', 'localhost:8080')
    api_key = os.getenv('LLM_API_KEY', 'dummy')  # Dummy for localhost if no key needed

    if 'openrouter.ai' in base_url_env:
        protocol = 'https://'
        path = '/api/v1'
        if not api_key or api_key == 'dummy':
            raise ValueError("LLM_API_KEY is required for OpenRouter")
    else:
        protocol = 'http://'
        path = '/v1'
        api_key = api_key or 'dummy'

    base_url = f"{protocol}{base_url_env}{path}"

    return OpenAI(
        api_key=api_key,
        base_url=base_url
    )

def call_llm(messages, model="qwen/qwen3-235b-a22b:free", **kwargs):
    """
    Makes a call to the LLM with the given messages.
    """
    client = get_llm_client()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        **kwargs
    )
    return response.choices[0].message.content