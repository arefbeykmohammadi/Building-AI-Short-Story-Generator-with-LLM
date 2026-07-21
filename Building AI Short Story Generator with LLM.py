

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import textwrap

model_name = "google/flan-t5-large"
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large")

def generate_short_story(topic):
    story_generator = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
    prompt = f"Write a detailed, engaging, and original short story about {topic}."
    story = story_generator(prompt,
                            max_length=1024,
                            num_return_sequences=1,
                            do_sample=True,
                            temperature=0.9,
                            top_k=50,
                            top_p=0.95
                            )[0]['generated_text']
    return "\n".join(textwrap.wrap(story, width=80))
if __name__ == "__main__":
    user_topic = input("Enter a topic for the short story:")
    print("\nGenerated Short Story:\n")
    print(generate_short_story(user_topic))