import json
import math
from collections import Counter
# import confusion matrix from sklearn
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


import pandas as pd


def counter_cosine_similarity(c1, c2):
    c1 = Counter(c1.split())
    c2 = Counter(c2.split())
    terms = set(c1).union(c2)
    dotprod = sum(c1.get(k, 0) * c2.get(k, 0) for k in terms)
    magA = math.sqrt(sum(c1.get(k, 0)**2 for k in terms))
    magB = math.sqrt(sum(c2.get(k, 0)**2 for k in terms))
    return dotprod / (magA * magB)

no_answer = "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden"

answers = {}
for model in ['instruct-igel-001', 'flan-ul2', 'openai', 'instruct-igel-001_2_epochs_all_data_train', 'falcon-40b-instruct']:
    print(model)
    stats = []
    with open(f"outputs/benchmark_{model}_instructHF_faq.json", "r", encoding='utf-8') as f:
        outputs = json.load(f)
    c_no_answer = 0
    print(outputs["errors"])
    for output in outputs["queries"]:
        if output["query_text"] in output["source_questions"]:
            found = True
        else:
            found = False
        try:
            sim = counter_cosine_similarity(output['answer'], no_answer)
        except ZeroDivisionError:
            sim = 0
        if sim > 0.4:
            answer_given = False
        else:
            print(output["answer"])
            answer_given = True
        stats.append({"found": found, "answer_given": answer_given})

    df = pd.DataFrame(stats)
    # print count grouped by found and no_answer_given
    print(df.groupby(["found", "answer_given"]).size())
    cm = confusion_matrix(df["found"], df["answer_given"])
    sns.heatmap(cm, annot=True, fmt='g', xticklabels=['answer_not_given', 'answer_given'], yticklabels=['not_found', 'found'])
    plt.title(f"Certainty of {model}")
    plt.savefig("outputs/certainty_" + model + ".png")
    plt.clf()





