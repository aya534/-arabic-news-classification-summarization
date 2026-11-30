
from src.summarization import nltk_summarizer

text = """
التكنولوجيا تساعد الإنسان في حياته اليومية.
تساهم التكنولوجيا في تطوير التعليم والطب.
تساعد وسائل النقل الحديثة على توفير الوقت.
أصبحت التكنولوجيا جزءا مهما من حياتنا.
"""

summary = nltk_summarizer(text, 2)

print("Original text:")
print(text)

print("\nSummary:")
print(summary)
