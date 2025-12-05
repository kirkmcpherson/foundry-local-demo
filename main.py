from foundry_local import FoundryLocalManager
import openai


alias = "qwen2.5-0.5b"

manager = FoundryLocalManager(alias)

client = openai.OpenAI(
    base_url=manager.endpoint,
    api_key=manager.api_key  # API key is not required for local usage
)

def main():
    print(f"Using model: {manager.get_model_info(alias).id}")
    print(f"Using endpoint: {manager.endpoint}")

    request = "What is the largest country in the world?"
    print(f"Sending request to the model: {request}")
    response = client.chat.completions.create(
        model=manager.get_model_info(alias).id,
        messages=[{"role": "user", "content": request}]
    )
    print(response.choices[0].message.content)

if __name__ == "__main__":
    main()
