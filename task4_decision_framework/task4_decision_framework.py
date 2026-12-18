import pandas as pd

# Task 4: Decision Framework and Proposal

problems = [
    {
        "Problem": "GST calculation on invoices",
        "Input Type": "Invoice amount, GST rate",
        "Output Type": "GST amount and total invoice",
        "Latency": "Low",
        "Cost": "Low",
        "Explainability": "High",
        "Tool Choice": "Rule-based Python calculation",
        "Human Review": "Review for complex tax cases",
        "AI Should Not Be Used": "Final tax filing decisions"
    },
    {
        "Problem": "Current leave balance of an employee",
        "Input Type": "Employee attendance and leave records",
        "Output Type": "Available leave balance",
        "Latency": "Low",
        "Cost": "Low",
        "Explainability": "High",
        "Tool Choice": "SQL database and Python",
        "Human Review": "HR approval for corrections",
        "AI Should Not Be Used": "Official leave approval"
    },
    {
        "Problem": "Ranking resumes for a role",
        "Input Type": "Resume and job description",
        "Output Type": "Ranked candidate list",
        "Latency": "Medium",
        "Cost": "Medium",
        "Explainability": "High",
        "Tool Choice": "NLP and semantic matching",
        "Human Review": "HR must review shortlisted candidates",
        "AI Should Not Be Used": "Final hiring decisions"
    },
    {
        "Problem": "Answering questions from a 60-page contract",
        "Input Type": "Contract document and user questions",
        "Output Type": "Answers with relevant references",
        "Latency": "Medium",
        "Cost": "Medium",
        "Explainability": "High",
        "Tool Choice": "RAG with LLM",
        "Human Review": "Legal team must verify answers",
        "AI Should Not Be Used": "Final legal decisions"
    },
    {
        "Problem": "Forecasting next month's sales",
        "Input Type": "Historical sales data",
        "Output Type": "Predicted sales figures",
        "Latency": "Medium",
        "Cost": "Medium",
        "Explainability": "High",
        "Tool Choice": "Time Series Forecasting / ML",
        "Human Review": "Sales manager reviews predictions",
        "AI Should Not Be Used": "Automatic financial commitments"
    }
]

# Create DataFrame
df = pd.DataFrame(problems)

# Display decision framework
print("\nTASK 4: DECISION FRAMEWORK AND PROPOSAL")
print("=" * 60)

print(df.to_string(index=False))

# Save results
df.to_csv("task4_decision_framework.csv", index=False)

# Save report
with open("task4_decision_framework.txt", "w", encoding="utf-8") as file:
    file.write("TASK 4: DECISION FRAMEWORK AND PROPOSAL\n")
    file.write("=" * 60 + "\n\n")
    file.write(df.to_string(index=False))

print("\nDecision framework completed successfully!")
print("CSV and TXT reports saved successfully.")