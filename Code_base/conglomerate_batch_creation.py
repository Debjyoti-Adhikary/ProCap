"""
This script contains a function that uses the OpenAI GPT-4 model to merge
multiple sentences into a single coherent statement.
For possible future uses, there's a parameter to include additional objects.
"""
import os
import openai
# from together import Together

# Requires the OPENAI_API_KEY environment variable to be set.
client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def conglomerate_sentences(sentences, objects=None):
    """
    Sends a request to GPT-4 to merge multiple sentences into one coherent statement.
    
    Args:
        sentences (list): A list of sentences to be merged.
        objects (list, optional): Additional objects to include if relevant.

    Returns:
        str: The final conglomerated sentence.
    """
    if not sentences or not isinstance(sentences, list):
        raise ValueError("Sentences must be a non-empty list of strings.")
    sentences = ", ".join(sentences)
    # Format the input text
    short_prompt = "Combine the following sentences from frames of a video, into a single concise sentence to caption the video:'{sentences}'. remove the ones not matching the context of others :\n\n"
    medium_prompt = "Combine the following sentences from frames of a video, into a single concise sentence of 10-12 words to caption the video remove the ones not matching the context of others: '{sentences}'. Only give the caption without any other text."
    long_prompt = "Combine the following sentences from frames of a video, into a single detailed sentence of 15-20 words to caption the video remove the ones not matching the context of others: '{sentences}'. Only give the caption without any other text."
    # input_text = "Combine the following sentences from frames of a video, into a single concise sentence to caption the video:'{sentences}'. remove the ones not matching the context of others :\n\n"
    
    # new_short_prompt = "Combine the following sentences from frames of a video, into a single concise sentence of 5-8 words to caption the video remove the ones not matching the context of others: '{sentences}'. Only give the caption without any other text."
    input_text = f"""
You are a summarization assistant. Your task is to consolidate overlapping
event captions and produce a concise, faithful summary.

Event captions:
{sentences}

Detected objects:
{objects}

Instructions:
1. Identify the non-redundant core events.
2. Combine them into a compact, fluent summary (1–2 sentences).
3. Mention only objects that appear in either the captions or the detected object list.
4. Do not infer or add any events, actions, or objects not present in the input.
"""
    # input_text = long_prompt.replace('{sentences}', sentences)
    # # input_text = input_text.replace('{sentences}', sentences)
    # # input_text += " ".join(sentences)

    # # If objects are provided, add them to the request
    # if objects:
    #     input_text += f"\n\nAdditionally, if relevant, include these objects: {', '.join(objects)}."

    # Send request to GPT-4
    response = client.chat.completions.create(
        model="gpt-4", #or "gpt-3.5-turbo"
        messages=[{"role": "user", "content": input_text}]
    )

    # Extract and return response
    return response.choices[0].message.content


def conglomerate_sentences_v2(sentences, objects=None, num_responses=1, input_text=None):
    """
    Sends a request to GPT-4 to merge multiple sentences into one coherent statement.
    
    Args:
        sentences (list): A list of sentences to be merged.
        objects (list, optional): Additional objects to include if relevant.
        num_responses (int, optional): Number of different responses to generate. Default is 3.

    Returns:
        list: A list of conglomerated sentences.
    """
    if not sentences or not isinstance(sentences, list):
        raise ValueError("Sentences must be a non-empty list of strings.")
    
    joined_captions = " ".join(sentences)
    input_text = input_text.replace('{frame captions}', joined_captions)
    # print(input_text)
    # return
    # If objects are provided, add them to the request
    if objects:
        input_text += f" Additionally, if relevant, include these objects: {', '.join(objects)}."
    print("==========final input text to gpt-4:")
    print(input_text)
    # return
    # Send request to GPT-4 with multiple response variations
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": input_text}],
        n=num_responses  # Request multiple responses
    )
    print("========== Raw response from gpt-4:")
    print(response)
    # Extract and return all generated responses
    return [choice.message.content.strip() for choice in response.choices]
    # return [choice["message"]["content"].strip() for choice in response["choices"]]

