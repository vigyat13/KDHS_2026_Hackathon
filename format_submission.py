import pandas as pd
import csv

#Read your current file
df = pd.read_csv("results.csv")


df = df.rename(columns={
    "story_id": "Story ID",
    "prediction": "Prediction",
    "rationale": "Rationale"
})

#Overwrite 'results.csv' with strict quoting options
df.to_csv(
    "results.csv", 
    index=False, 
    quoting=csv.QUOTE_ALL 
)

print("✅ results.csv is now strictly formatted and ready to submit!")