import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import time
import warnings
warnings.filterwarnings('ignore')

# Start timing
start_time = time.time()

# Load the data
df = pd.read_csv('StudentPerformanceFactors.csv')

print("Preparing data for Apriori algorithm...")

# Convert numerical variables to categorical bins for association rule mining
def create_transactions(df):
    transactions = []
    
    for _, row in df.iterrows():
        transaction = []
        
        # Convert numerical variables to categories
        # Hours studied
        if row['Hours_Studied'] < 15:
            transaction.append('Low_Study_Hours')
        elif row['Hours_Studied'] < 25:
            transaction.append('Medium_Study_Hours')
        else:
            transaction.append('High_Study_Hours')
            
        # Attendance
        if row['Attendance'] < 70:
            transaction.append('Low_Attendance')
        elif row['Attendance'] < 85:
            transaction.append('Medium_Attendance')
        else:
            transaction.append('High_Attendance')
            
        # Previous Scores
        if row['Previous_Scores'] < 60:
            transaction.append('Low_Previous_Scores')
        elif row['Previous_Scores'] < 80:
            transaction.append('Medium_Previous_Scores')
        else:
            transaction.append('High_Previous_Scores')
            
        # Sleep Hours
        if row['Sleep_Hours'] < 6:
            transaction.append('Low_Sleep')
        elif row['Sleep_Hours'] < 8:
            transaction.append('Medium_Sleep')
        else:
            transaction.append('High_Sleep')
            
        # Exam Score (target)
        if row['Exam_Score'] < 65:
            transaction.append('Low_Exam_Score')
        elif row['Exam_Score'] < 75:
            transaction.append('Medium_Exam_Score')
        else:
            transaction.append('High_Exam_Score')
            
        # Add categorical variables as they are
        transaction.extend([
            f"Parental_Involvement_{row['Parental_Involvement']}",
            f"Access_to_Resources_{row['Access_to_Resources']}",
            f"Extracurricular_{'Yes' if row['Extracurricular_Activities'] == 'Yes' else 'No'}",
            f"Motivation_{row['Motivation_Level']}",
            f"Internet_{'Yes' if row['Internet_Access'] == 'Yes' else 'No'}",
            f"Income_{row['Family_Income']}",
            f"Teacher_Quality_{row['Teacher_Quality']}",
            f"School_Type_{row['School_Type']}"
        ])
        
        transactions.append(transaction)
    
    return transactions

# Create transaction data
transactions = create_transactions(df)

# Convert to one-hot encoded format
print("Encoding transactions...")
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df_encoded = pd.DataFrame(te_ary, columns=te.columns_)

print(f"Number of transactions: {len(transactions)}")
print(f"Number of items: {len(te.columns_)}")

# Apply Apriori algorithm
print("\nRunning Apriori algorithm...")
frequent_itemsets = apriori(df_encoded, 
                          min_support=0.1, 
                          use_colnames=True,
                          max_len=3)

print(f"Found {len(frequent_itemsets)} frequent itemsets")

# Generate association rules
print("Generating association rules...")
rules = association_rules(frequent_itemsets, 
                         metric="confidence", 
                         min_threshold=0.6)

# End timing
end_time = time.time()
execution_time = end_time - start_time

# Display results
print("\n" + "="*60)
print("APRIORI ALGORITHM RESULTS - ASSOCIATION RULE MINING")
print("="*60)
print(f"Execution Time: {execution_time:.4f} seconds")
print(f"Dataset: {len(df)} student records")
print(f"Frequent Itemsets: {len(frequent_itemsets)}")
print(f"Association Rules Found: {len(rules)}")

# Display top frequent itemsets
print(f"\nTOP 10 FREQUENT ITEMSETS (min_support=0.1):")
print("="*50)
frequent_itemsets['support'] = frequent_itemsets['support'].round(4)
top_itemsets = frequent_itemsets.nlargest(10, 'support')[['support', 'itemsets']]
for _, row in top_itemsets.iterrows():
    items = ', '.join(list(row['itemsets']))
    print(f"Support: {row['support']:.4f} | Items: {items}")

# Display top association rules
if len(rules) > 0:
    print(f"\nTOP 10 ASSOCIATION RULES (min_confidence=0.6):")
    print("="*60)
    rules = rules.round({'support': 4, 'confidence': 4, 'lift': 4})
    top_rules = rules.nlargest(10, 'lift')[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    
    for _, rule in top_rules.iterrows():
        antecedents = ', '.join(list(rule['antecedents']))
        consequents = ', '.join(list(rule['consequents']))
        print(f"Rule: IF {antecedents} -> THEN {consequents}")
        print(f"     Support: {rule['support']:.4f}, Confidence: {rule['confidence']:.4f}, Lift: {rule['lift']:.4f}")
        print()
else:
    print("\nNo association rules found with the current thresholds.")
    print("Try lowering min_support or min_confidence thresholds.")

# Additional analysis
print("\n" + "="*50)
print("PERFORMANCE-RELATED ASSOCIATION RULES")
print("="*50)

# Filter rules related to exam performance
performance_rules = rules[
    rules['consequents'].apply(lambda x: any('Exam_Score' in item for item in x)) |
    rules['antecedents'].apply(lambda x: any('Exam_Score' in item for item in x))
]

if len(performance_rules) > 0:
    performance_rules = performance_rules.nlargest(5, 'lift')
    for _, rule in performance_rules.iterrows():
        antecedents = ', '.join(list(rule['antecedents']))
        consequents = ', '.join(list(rule['consequents']))
        print(f"IF {antecedents} -> THEN {consequents}")
        print(f"   Support: {rule['support']:.4f}, Confidence: {rule['confidence']:.4f}, Lift: {rule['lift']:.4f}")
        print()
else:
    print("No performance-related rules found with current thresholds.")