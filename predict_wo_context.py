import json
import os

import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import pipeline

tokenizer = AutoTokenizer.from_pretrained("philschmid/instruct-igel-001")
model = AutoModelForCausalLM.from_pretrained("/workspace/instruct-igel-001/latest_run/checkpoint-80")

questions_csv = pd.read_csv("../data/test_questions.csv", encoding="utf-8")
out = {"results": []}
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
for question in questions_csv["Question"].tolist():
    prediction = pipe(question)
    out["results"].append({"question": question, "prediction": prediction})


# save predictions to json
with open(os.path.join("outputs", "predictions_wo_context_trained_igel.json"), "w") as f:
    json.dump(out, f)
