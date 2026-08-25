import asyncio
import json
import time
import statistics
import aiohttp

# --- CONFIGURATION ---
API_URL = "http://localhost:8000/v1/chat/completions"  # Change to 11434 for Ollama
MODEL_NAME = "/Users/vijaythirugnanam/Documents/inf-svc/model-mlx"                        # Change to your loaded model name
API_KEY = "token"                                       # Optional API key
CONCURRENCY = 10                                        # Number of concurrent users/streams
TOTAL_REQUESTS = 20                                     # Total requests to evaluate
PROMPT = "Write a comprehensive 200-word summary explaining how satellite communications work."
MAX_TOKENS = 150                                        # Tokens to generate per request
# ---------------------

async def send_request(session, req_id, semaphore):
    async with semaphore:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}"
        }
        payload = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MAX_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True}
        }

        start_time = time.perf_counter()
        first_token_time = None
        output_text = ""
        completion_tokens = 0
        prompt_tokens = 0

        try:
            async with session.post(API_URL, json=payload, headers=headers) as response:
                if response.status != 200:
                    print(f"Request {req_id} failed with status {response.status}")
                    return None

                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if not line or line == "data: [DONE]":
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # Record Time to First Token (TTFT)
                    if first_token_time is None and data.get("choices") and data["choices"][0].get("delta", {}).get("content"):
                        first_token_time = time.perf_counter()

                    # Capture usage metadata if provided by the backend
                    if "usage" in data and data["usage"]:
                        completion_tokens = data["usage"].get("completion_tokens", 0)
                        prompt_tokens = data["usage"].get("prompt_tokens", 0)

                    # Extract text content delta
                    if data.get("choices") and data["choices"][0].get("delta", {}).get("content"):
                        output_text += data["choices"][0]["delta"]["content"]

                end_time = time.perf_counter()

                # Fallback estimation if usage stats are not returned by the backend (approx. 4 chars per token)
                if completion_tokens == 0:
                    completion_tokens = len(output_text) // 4

                ttft = (first_token_time - start_time) if first_token_time else (end_time - start_time)
                total_duration = end_time - start_time
                decode_duration = end_time - (first_token_time or start_time)

                return {
                    "req_id": req_id,
                    "ttft": ttft,
                    "total_duration": total_duration,
                    "decode_duration": decode_duration,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
        except Exception as e:
            print(f"Request {req_id} encountered an error: {e}")
            return None

async def main():
    semaphore = asyncio.Semaphore(CONCURRENCY)
    print(f"Starting Benchmark: {TOTAL_REQUESTS} requests across {CONCURRENCY} concurrent workers...")
    
    async with aiohttp.ClientSession() as session:
        overall_start = time.perf_counter()
        tasks = [send_request(session, i, semaphore) for i in range(TOTAL_REQUESTS)]
        results = await asyncio.gather(*tasks)
        overall_end = time.perf_counter()

    # Filter valid results
    valid_results = [r for r in results if r is not None]
    if not valid_results:
        print("All requests failed. Benchmark aborted.")
        return

    # Metrics Calculation
    total_elapsed = overall_end - overall_start
    total_generated_tokens = sum(r["completion_tokens"] for r in valid_results)
    total_prompt_tokens = sum(r["prompt_tokens"] for r in valid_results)
    
    ttfts = [r["ttft"] for r in valid_results]
    durations = [r["total_duration"] for r in valid_results]

    # Overall System Metrics
    system_throughput = total_generated_tokens / total_elapsed
    total_token_throughput = (total_generated_tokens + total_prompt_tokens) / total_elapsed

    print("\n" + "="*45)
    print(" BENCHMARK RESULTS")
    print("="*45)
    print(f"Total Wall Clock Time:   {total_elapsed:.2f} seconds")
    print(f"Completed Requests:      {len(valid_results)} / {TOTAL_REQUESTS}")
    print(f"Total Output Tokens:     {total_generated_tokens}")
    print(f"Total Input Tokens:      {total_prompt_tokens}")
    print("-" * 45)
    print(f"System Output Throughput:  {system_throughput:.2f} tok/s (Total Generated / Elapsed)")
    print(f"System Total Throughput:   {total_token_throughput:.2f} tok/s (Input + Output / Elapsed)")
    print("-" * 45)
    print(f"Avg Time to First Token:   {statistics.mean(ttfts):.3f} s")
    print(f"Median TTFT:              {statistics.median(ttfts):.3f} s")
    print(f"P95 TTFT:                 {statistics.quantiles(ttfts, n=20)[18]:.3f} s")
    print(f"Avg Request Latency:       {statistics.mean(durations):.2f} s")
    print("="*45)

if __name__ == "__main__":
    asyncio.run(main())