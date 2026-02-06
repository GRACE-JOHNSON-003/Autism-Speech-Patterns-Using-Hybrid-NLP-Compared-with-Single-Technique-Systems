import random
import pandas as pd

sad_templates = [
    "I feel sad",
    "I feel lonely",
    "nobody talks to me",
    "my friend hates me",
    "I feel tired today",
    "I am scared of people",
    "I feel nervous at school",
    "I don't want to talk",
    "I feel ignored",
    "I want to stay alone",
    "I feel uncomfortable",
    "I feel anxious",
    "I feel stressed",
    "I want to cry",
    "I feel overwhelmed"
]

happy_templates = [
    "I feel happy",
    "I am excited",
    "I like playing games",
    "I enjoy music",
    "I feel calm",
    "I am smiling",
    "I feel safe",
    "I like my favorite toy",
    "I enjoy cartoons",
    "I feel relaxed",
    "I am proud of myself",
    "I like drawing",
    "I feel peaceful",
    "I am laughing",
    "I feel good today"
]

angry_templates = [
    "I am angry",
    "stop talking",
    "too much noise",
    "I feel irritated",
    "I am frustrated",
    "leave me alone",
    "I don't like this",
    "I feel mad",
    "I am annoyed",
    "this is not fair",
    "people are disturbing me",
    "I hate loud sounds",
    "I don't want this",
    "stop stop no",
    "I feel upset"
]

data = []

for _ in range(200):
    data.append([random.choice(sad_templates), "sad"])

for _ in range(170):
    data.append([random.choice(happy_templates), "happy"])

for _ in range(170):
    data.append([random.choice(angry_templates), "angry"])

df = pd.DataFrame(data, columns=["text", "label"])

try:
    df.to_csv("data/autism_data_500.csv", index=False)
    print("Dataset generated with", len(df), "rows")
except Exception as e:
    print(f"Error saving dataset: {e}")