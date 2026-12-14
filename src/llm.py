
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline
)

from langchain_huggingface import HuggingFacePipeline


# Model name
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# Load model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="auto"
)


# Create text generation pipeline
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=300,
    temperature=0.3,
    do_sample=True,
    return_full_text=False
)


# Connect with LangChain
llm = HuggingFacePipeline(
    pipeline=pipe
)


def generate_answer(question):

    prompt = f"""
    You are a helpful AI assistant.

    Answer the following question clearly.

    Question: {question}

    Answer:
    """

    response = llm.invoke(prompt)

    return response


if __name__ == "__main__":

    question = "What is machine learning?"

    answer = generate_answer(question)

    print("\nGenerated Answer:")
    print(answer)
