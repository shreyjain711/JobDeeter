import os
import json
import threading
import openai


def load_config(path='config.json'):
    """Load configuration from JSON file."""
    # Try project root first, then relative to caller
    for candidate in [path, os.path.join(os.path.dirname(__file__), '..', path)]:
        if os.path.exists(candidate):
            with open(candidate, 'r') as f:
                return json.load(f)
    raise FileNotFoundError(f"Config file not found: {path}")


class ModelClient:
    """
    Thread-safe OpenAI client with semaphore-based concurrency control.
    
    Usage:
        client = ModelClient()              # reads config.json
        result = client.complete(prompt)    # blocks if at semaphore limit
    """
    
    def __init__(self, config_path='config.json'):
        config = load_config(config_path)
        
        self._model = config.get('openai', {}).get('model', 'gpt-5-nano')
        self._timeout = config.get('openai', {}).get('timeout', 60)
        max_threads = config.get('concurrency', {}).get('max_openai_threads', 50)
        
        self._semaphore = threading.Semaphore(max_threads)
        self._client = None
        self._client_lock = threading.Lock()
    
    def _get_client(self):
        """Lazy-init the OpenAI client (deferred until first use so dotenv can load first)."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        return self._client
    
    @property
    def model(self):
        return self._model
    
    def complete(self, prompt, system_msg=None, response_format=None):
        """
        Send a chat completion request, respecting the semaphore limit.
        Blocks if max concurrent requests are already in flight.
        
        Returns the content string from the first choice, or None on failure.
        """
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": prompt})
        
        kwargs = {
            "model": self._model,
            "messages": messages,
            "timeout": self._timeout,
        }
        if response_format:
            kwargs["response_format"] = response_format
        
        with self._semaphore:
            try:
                response = self._get_client().chat.completions.create(**kwargs)
                return response.choices[0].message.content
            except Exception as e:
                print(f"[ModelClient] API error: {e}")
                return None
