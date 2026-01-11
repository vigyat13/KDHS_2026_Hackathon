"""
Extract backstories from train.csv into individual .txt files inside
backstories
"""
import pandas as pd
import os

def extract_backstories():
    
    os.makedirs('data/backstories', exist_ok=True)
    
    # Read train.csv
    print("Reading train.csv...")
    train_df = pd.read_csv('data/train.csv')
    
    print(f"\nDataset Info:")
    print(f"  Rows: {len(train_df)}")
    print(f"  Columns: {train_df.columns.tolist()}")
    print(f"\nFirst row preview:")
    print(train_df.head(1))
    
    
    id_col = None
    backstory_col = None
    
    for col in train_df.columns:
        col_lower = col.lower()
        if 'story' in col_lower and 'id' in col_lower:
            id_col = col
        elif 'backstory' in col_lower or 'back_story' in col_lower:
            backstory_col = col
    
    
    if id_col is None:
        id_col = train_df.columns[0]
        print(f"\n⚠ Using column '{id_col}' as story_id")
    
    if backstory_col is None:
        backstory_col = train_df.columns[1]
        print(f"⚠ Using column '{backstory_col}' as backstory")
    
    print(f"\nExtracting backstories...")
    print(f"  ID column: {id_col}")
    print(f"  Backstory column: {backstory_col}")
    
    
    count = 0
    for idx, row in train_df.iterrows():
        story_id = str(row[id_col])
        backstory = str(row[backstory_col])
        
        
        if pd.isna(backstory) or len(backstory.strip()) < 10:
            print(f"  ⚠ Skipping {story_id}: backstory too short or empty")
            continue
        
        
        filename = f"data/backstories/{story_id}_backstory.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(backstory)
        
        count += 1
        
        
        if count <= 3:
            print(f"  ✓ Created: {filename}")
            print(f"    Preview: {backstory[:100]}...")
    
    print(f"\n✅ Extracted {count} backstories to data/backstories/")
    
    
    files = os.listdir('data/backstories')
    txt_files = [f for f in files if f.endswith('.txt')]
    print(f"✅ Verified: {len(txt_files)} .txt files in data/backstories/")
    
    return count

if __name__ == "__main__":
    try:
        count = extract_backstories()
        if count == 0:
            print("\n❌ ERROR: No backstories extracted!")
            print("Check the CSV file format and column names.")
    except FileNotFoundError:
        print("\n❌ ERROR: data/train.csv not found!")
        print("Make sure you've moved train.csv to the data/ directory.")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()