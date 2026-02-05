from flask import Flask, render_template, request
import pandas as pd
import re
import pickle
import torch
#from transformers import T5Tokenizer
#from transformers import PegasusTokenizer
import random
import json


app = Flask(__name__)


#model = pickle.load(open('fine_tuned_t5_model.pkl', 'rb'))
#tokenizer = T5Tokenizer.from_pretrained('t5-small')


with open('fine_tuned_t5_model.pkl', 'rb') as f:
    t5_data = pickle.load(f)

model = t5_data['model']
tokenizer = t5_data['tokenizer']

model.eval()   # VERY IMPORTANT


#pegasus_model = pickle.load(open('pegasus-large-finetuned.pkl', 'rb'))
#pegasus_tokenizer = PegasusTokenizer.from_pretrained("google/pegasus-large")

#with open('pegasus-large-finetuned.pkl', 'rb') as f:
#    pegasus_model = pickle.load(f)

#pegasus_model.eval()

# Load tokenizer that matches fine-tuned model
#pegasus_tokenizer = PegasusTokenizer.from_pretrained(
#    "google/pegasus-large"
#)


#th_model = pickle.load(open('t5-hybrid-initial.pkl', 'rb'))

# Load LED (Mahabharata) model
with open("mahabharata_led_model.pkl", "rb") as f:
    led_data = pickle.load(f)

led_model = led_data["model"]
led_tokenizer = led_data["tokenizer"]

led_model.eval()


#def generate_summaryt5(text, max_length=300):
#    inputs = tokenizer.encode("summarize: " + text, return_tensors="pt", max_length=512, truncation=True)
#    summary_ids = model.generate(inputs, max_length=max_length, num_beams=4, early_stopping=True)
#    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
#    return summary

def generate_summaryt5(text, max_length=300):
    inputs = tokenizer(
        "summarize: " + text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)



#def generate_summaryPG(text,max_length=300):
#    inputs = pegasus_tokenizer(text, truncation=True, padding='longest', return_tensors="pt")
#    summary_ids = pegasus_model.generate(inputs['input_ids'], max_length=max_length, num_beams=9, early_stopping=True)
#    summary = pegasus_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
#    return summary


#def generate_summaryTH(text, max_length=300):
#    preprocess_text = text.strip().replace("\n", "")
#    t5_prepared_Text = "summarize: " + preprocess_text
#    tokenized_text = tokenizer.encode(t5_prepared_Text, return_tensors="pt")
#    summary_ids = model.generate(tokenized_text,num_beams=4,no_repeat_ngram_size=2,min_length=30,max_length=max_length,early_stopping=True)
#    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
#    return summary

def generate_summary_led(text, max_new_tokens=300):
    inputs = led_tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    with torch.no_grad():
        summary_ids = led_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens
        )

    return led_tokenizer.decode(summary_ids[0], skip_special_tokens=True)


# Load data from CSV
data = pd.read_csv('df_summarized1.csv')
characters = data[['characters', 'summary']]


desired_characters = ["Arjuna", "Bhima", "Draupadi", "Karna", "Duryodhana","Krishna", "Dronacharya", "Nakula", "Abhimanyu","Kalki","Kunti","Madri","Indra","Jatayu","Gandhari","Ghatotkaca","Garuda"]


with open('character_images.json') as json_file:
    character_images = json.load(json_file)


def replace_names_with_images(summary):
    """
    Safely replace character names with image tags
    without breaking existing HTML.
    """

    # Sort names by length (important: Dronacharya before Drona)
    names = sorted(character_images.keys(), key=len, reverse=True)

    # Build regex pattern with word boundaries
    pattern = r'\b(' + '|'.join(map(re.escape, names)) + r')\b'

    def replacer(match):
        name = match.group(0)
        img_path = character_images.get(name)

        if not img_path:
            return name

        return (
            f'<img src="{img_path}" alt="{name}" '
            f'width="75" height="75" '
            f'style="vertical-align: middle; margin: 0 6px;">'
            f'({name})'
        )

    # Single-pass substitution (CRITICAL)
    return re.sub(pattern, replacer, summary)



def get_keyphrases(character):
    keyphrases = []
    with open('SBH-similar_keyphrases.txt', 'r') as file:
        for line in file:
            parts = line.strip().split("\t")
            if parts[0] == character:
                keyphrases = parts[1].split(", ")
                break
    
    # Return 5 random keyphrases or fewer if the total is less than 5
    return random.sample(keyphrases, min(5, len(keyphrases)))



@app.route('/')
def index():
    # Filter the characters to include only the desired ones
    character_names = [name for name in desired_characters if name in characters['characters'].values]
    #og index.html
    return render_template('index1.html', character_names=character_names)

@app.route('/summary', methods=['POST'])
def summary():
    selected_character = request.form.get('character')

    # Safety check
    if not selected_character:
        return "No character selected", 400

    # Fetch summary from CSV
    row = characters[characters['characters'] == selected_character]

    if row.empty:
        summary_text = "No summary available for this character."
    else:
        summary_text = row.iloc[0]['summary']

    # Get keyphrases
    keyphrases = get_keyphrases(selected_character)

    # Replace character names with images
    updated_summary = replace_names_with_images(summary_text)

    # Get character image
    character_image = character_images.get(
        selected_character,
        "/static/images/default.jpg"
    )

    return render_template(
        'summary_temp.html',
        character=selected_character,
        summary=summary_text,
        updated_summary=updated_summary,
        character_image=character_image,
        keyphrases=keyphrases
    )

# Route to summarize text input
@app.route('/summarize', methods=['POST'])
def summarize_text():
    if request.method == 'POST':
        text = request.form['text']
        model_type = request.form['model_type']
        if model_type == 't5':
            summary_text = generate_summaryt5(text)
            summary_text1 = replace_names_with_images(summary_text)
        #elif model_type == 'pegasus':
            #summary_text = generate_summaryPG(text)
            #summary_text1 = replace_names_with_images(summary_text)
        else:
            summary_text = generate_summary_led(text)
            summary_text1 = replace_names_with_images(summary_text)

    return render_template('after1.html', summary=summary_text,img_summary=summary_text1)


@app.route('/home')
def main():
    return render_template('index2.html')



if __name__ == '__main__':
    app.run(debug=True)
