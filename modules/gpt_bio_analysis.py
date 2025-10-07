# modules/gpt_bio_analysis.py
import openai

# Set your API key here
openai.api_key = "your_openai_api_key_here"

def analyze_bio_text(bio: str) -> bool:
    prompt = f"Analyze the following Instagram bio text and tell if it looks suspicious or from a fake account: \"{bio}\". Answer only with 'FAKE' or 'GENUINE'."
    
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        result = response.choices[0].message["content"].strip().upper()
        return result == "FAKE"
    except Exception as e:
        print(f"GPT API Error: {e}")
        return False  # Default to genuine if API fails
