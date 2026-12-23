from modules.classifier import classify_document
from modules.summarizer import summarize

test_cases = [
    ("sports_test", "The cricket tournament final saw the batsman score a century. The team won the championship with a hat trick. Stadium was packed with spectators."),
    ("tech_test", "Python programming with machine learning algorithms. The neural network API uses deep learning framework. Software engineering with cloud computing."),
    ("health_test", "Patient diagnosis shows symptoms of hypertension. Doctor prescribed medication for cardiovascular disease. Hospital treatment and clinical trials."),
    ("politics_test", "The parliament session debated the new government legislation. The prime minister addressed the cabinet on election results. Political party manifesto."),
    ("business_test", "Quarterly revenue and profit margins exceeded expectations. The CEO announced merger and acquisition strategy. Stock market investment portfolio."),
    ("multi_field", "The cricket player won the championship. The software algorithm uses machine learning. Patient treatment at hospital clinic."),
]

for name, text in test_cases:
    r = classify_document(text)
    print(name, ":", r["category"], "conf=" + str(round(r["confidence"] * 100)) + "%", "multi=" + str(r.get("is_multi_field", False)), "lang=" + r["language"])

print()
print("Summary test (English output forced):")
result = summarize("The cricket match was spectacular. India won the championship beating Australia. The batsman scored a brilliant century in the final over.")
print("Method:", result["method"])
print("Summary:", result["summary"][:300])
