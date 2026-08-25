import time
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="token")

start_time = time.perf_counter()
first_token_time = None
output_tokens = 0

response = client.chat.completions.create(
    # model="mlx-community/Llama-3.2-3B-Instruct-4bit",
    model="/Users/vijaythirugnanam/Documents/inf-svc/model-mlx",
    messages=[{"role": "user", "content": "Write a 300-word essay on space exploration."}],
    stream=True,
    stream_options={"include_usage": True}  # Requests precise token counts from the server
)

for chunk in response:
    if chunk.choices and chunk.choices[0].delta.content:
        if first_token_time is None:
            first_token_time = time.perf_counter()  # TTFT recorded
            
    # Capture usage metadata if available at the end of stream
    if chunk.usage:
        output_tokens = chunk.usage.completion_tokens

end_time = time.perf_counter()

# Calculation
ttft = first_token_time - start_time if first_token_time else 0
decode_time = end_time - first_token_time if first_token_time else (end_time - start_time)
tok_per_sec = output_tokens / decode_time if decode_time > 0 else 0

print(f"Time to First Token (TTFT): {ttft:.3f} s")
print(f"Decode Duration: {decode_time:.3f} s")
print(f"Output Tokens: {output_tokens}")
print(f"Generation Speed: {tok_per_sec:.2f} tok/s")