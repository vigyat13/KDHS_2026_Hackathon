# Narrative Consistency Analysis Pipeline
## Kharagpur Data Science Hackathon 2026 - Team MasterMinds

**Track A: Systems Reasoning with NLP and Generative AI**

---

## 📋 Overview

This project implements an advanced narrative consistency detection system that analyzes whether hypothetical character backstories are consistent with long-form narratives (100k+ word novels). The solution leverages:

- **Pathway Framework** for document ingestion and vector-based retrieval (Track A requirement)
- **Multi-LLM Fallback System** with OpenRouter (DeepSeek) and Groq (Llama 3.3)
- **Chain-of-Thought Reasoning** for claim extraction and evidence analysis
- **Semantic Search** with sentence transformers for long-context handling

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Main Pipeline                        │
│                    (main.py)                            │
└──────────────┬──────────────────────────────────────────┘
               │
       ┌───────┴────────┐
       │                │
┌──────▼──────┐  ┌─────▼──────────┐
│  Ingestion  │  │   Reasoning    │
│ (Pathway)   │  │   (Chain-of-   │
│             │  │    Thought)    │
└──────┬──────┘  └────────┬───────┘
       │                  │
       │         ┌────────▼─────────┐
       │         │  LLM Fallback    │
       └─────────►  Manager         │
                 │ (OpenRouter/Groq)│
                 └──────────────────┘
```

---

## 🚀 Installation & Setup

### Prerequisites

- **Python 3.8+** 
- **API Keys:**
  - OpenRouter API Key (get from https://openrouter.ai)
  - Groq API Key (get from https://console.groq.com)

---

### Step-by-Step Setup

#### Step 1: Extract the Submission

```bash
unzip MasterMinds_KDSH_2026.zip
cd MasterMinds_KDSH_2026
```

#### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Linux/Mac:
source venv/bin/activate

# On Windows (Command Prompt):
venv\Scripts\activate

# On Windows (PowerShell):
venv\Scripts\Activate.ps1
```

#### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```
###
- If on Windows ERROR POPS!
- Install pathway outside requirements.txt(pip install pathway>=0.13.0)
###

####

This installs:
- pathway (Pathway framework - Track A requirement)
- groq (Groq API client)
- sentence-transformers (for embeddings)
- pandas, numpy, scikit-learn (data processing)
- aiohttp (async HTTP for OpenRouter)
- tqdm (progress bars)

#### Step 4: **CRITICAL - Set API Keys**

**You MUST export API keys BEFORE running the code!** (MANDATORY:This Way Only)

##### On Linux/Mac/WSL:
```bash
export OPENROUTER_API_KEY="sk-or-v1-xxxxxxxxxxxxxxxxxxxxx"
export GROQ_API_KEY="gsk_xxxxxxxxxxxxxxxxxxxxx"
```

##### On Windows (Command Prompt):
```cmd
set OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxx
set GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxx
```

##### On Windows (PowerShell):
```powershell
$env:OPENROUTER_API_KEY="sk-or-v1-xxxxxxxxxxxxxxxxxxxxx"
$env:GROQ_API_KEY="gsk_xxxxxxxxxxxxxxxxxxxxx"
```

**Verify keys are set:**
```bash
# Linux/Mac/WSL:
echo $OPENROUTER_API_KEY

# Windows CMD:
echo %OPENROUTER_API_KEY%

# Windows PowerShell:
echo $env:OPENROUTER_API_KEY
```

---

## 📂 Data Structure

Your `data/` directory should look like this:

```
data/
├── train.csv              # Training data with ground truth labels
├── test.csv               # Test data (unlabeled - for predictions)
├── narratives/            # Full novel text files
│   ├── The Count of Monte Cristo.txt
│   ├── Treasure Island.txt
│   ├── The Three Musketeers.txt
│   └── ... (more novels)
└── backstories/           # Individual backstory text files (optional)
    ├── 1_backstory.txt
    ├── 2_backstory.txt
    └── ...
```

### CSV Format

Both `train.csv` and `test.csv` have this structure:

```csv
id,book_name,char,caption,content,label
1,The Count of Monte Cristo,Noirtier,"Brief desc","Full backstory text...",1
2,Treasure Island,Jim Hawkins,"Brief desc","Full backstory text...",0
```

**Columns:**
- `id`: Unique story identifier
- `book_name`: Novel name (must match filename in `narratives/` folder)
- `char`: Character name
- `caption`: Short backstory description
- `content`: **The actual backstory text** (this is what gets analyzed)
- `label`: Ground truth (1=Consistent, 0=Inconsistent) - **only in train.csv**

**Important:** The backstory is stored in the `content` column of the CSV, NOT in separate files. The `backstories/` folder is optional and not used by default.

---

## ▶️ Running the Pipeline

### Full Execution

```bash
# IMPORTANT: Make sure you've activated venv and exported API keys!
# Then run:

python main.py
```

### What Happens:

1. **Loads Data:**
   - Reads `data/train.csv` (for validation)
   - Reads `data/test.csv` (for predictions)

2. **Ingests Narratives into Pathway:**
   - Extracts unique book names from test.csv
   - Loads each novel from `data/narratives/`
   - Chunks text (500 chars, 200 overlap)
   - Generates embeddings
   - Stores in Pathway vector store

3. **Analyzes Test Set:**
   - For each test example:
     - Loads narrative text from `book_name.txt`
     - Extracts backstory from CSV `content` column
     - Performs consistency analysis (see below)
   - Saves predictions to `results.csv`

4. **Validation (Optional):**
   - Runs on a sample of training data
   - Computes accuracy metrics
   - Shows performance statistics

### Analysis Process (Per Example):

```
1. Extract Claims: Break backstory into atomic verifiable claims
   Example: "Character was born in Paris" → Claim object
   
2. Gather Evidence: For each claim, search narrative using Pathway
   Example: Search "born in Paris" → Retrieve relevant chunks
   
3. Analyze Claims: Compare each claim against evidence (parallel)
   Example: "Evidence says 'born in Marseilles' → CONTRADICTION"
   
4. Aggregate Verdict: Combine claim analyses into final prediction
   - If contradictions found (confidence > 0.6) → Prediction = 0
   - If no contradictions → Prediction = 1
```

---

## 📊 Output Files

After running `python main.py`, you'll get:

### 1. results.csv (Required Format)
```csv
Story ID,Prediction,Rationale
"1","1","Consistent. Verified 5 claims against narrative."
"2","0","Contradiction found: Character age conflicts with timeline."
```

### 2. results_detailed.json (Full Analysis)
```json
[
  {
    "story_id": "1",
    "prediction": 1,
    "rationale": "Consistent. Verified 5 claims against narrative.",
    "book_name": "The Count of Monte Cristo",
    "character": "Noirtier",
    "confidence": 0.82,
    "num_claims": 8,
    "contradictions": 0,
    "supports": 5,
    "processing_time": 12.4,
    "success": true
  }
]
```

### 3. analysis.log (Execution Logs)
```
2026-01-11 10:30:15 - INFO - Loading datasets...
2026-01-11 10:30:16 - INFO - Loaded 30 test examples
2026-01-11 10:30:16 - INFO - Initializing Pathway document store...
...
```

---

## 🔧 Configuration

Adjust parameters in `llm_fallback.py`:

```python
OPTIMIZED_CONFIG = {
    "chunk_size": 500,           # Characters per chunk
    "overlap": 200,              # Overlap between chunks
    "retrieval_k": 15,           # Initial retrieval results
    "confidence_threshold": 0.7, # Minimum confidence for decisions
    "violation_threshold": 3,    # Min contradictions for "Inconsistent"
}
```

---

## 🧪 Testing on Small Subset

To test on just 5 examples (for debugging):

Edit `main.py`, line ~260:
```python
# Change this:
results = await analyzer.analyze_dataset(analyzer.test_data, has_labels=False)

# To this:
results = await analyzer.analyze_dataset(
    analyzer.test_data, 
    has_labels=False,
    max_examples=5  # Test on first 5 only
)
```

---

## 🛠️ Troubleshooting

### ❌ Error: "No LLM providers configured"
**Solution:** You forgot to export API keys! See Step 4 above.

### ❌ Error: "Narrative not found: Book Name"
**Cause:** The `book_name` in CSV doesn't match the filename in `data/narratives/`

**Solution:** 
- Check exact spelling: `"The Count of Monte Cristo.txt"` vs `"The Count Of Monte Cristo.txt"`
- Ensure `.txt` extension exists
- Check for extra spaces

### ❌ Error: "Pathway not available"
**Solution:** 
```bash
pip install pathway>=0.13.0
```

### ❌ Rate Limit Errors
**Solution:** The system automatically falls back to Groq. If both fail, wait 1-2 minutes.

### ❌ Memory Issues
**Solution:** 
- Process fewer examples at once (reduce `max_examples`)
- Use a machine with 16GB+ RAM for large datasets

---

## 📝 Understanding Train vs Test

### Training Set (train.csv)
- **Has labels:** `label` column contains ground truth (1 or 0)
- **Purpose:** Used for validation and error analysis
- **In our code:** We run a sample analysis and compute accuracy metrics

```python
# In main.py:
if analyzer.train_data is not None:
    train_results = await analyzer.analyze_dataset(
        analyzer.train_data,
        has_labels=True,  # Labels available
        max_examples=10   # Sample for validation
    )
    analyzer.evaluate_results(train_results)
```

Output:
```
Overall Accuracy: 80.00% (8/10)
High Confidence Accuracy (>0.7): 90.00%
```

### Test Set (test.csv)
- **No labels:** No `label` column
- **Purpose:** Generate predictions for submission
- **In our code:** We analyze all examples and save to `results.csv`

```python
# In main.py:
if analyzer.test_data is not None:
    results = await analyzer.analyze_dataset(
        analyzer.test_data, 
        has_labels=False  # No labels
    )
    analyzer.save_results(results, "results.csv")
```

---

## 📈 System Requirements

- **RAM:** 8GB minimum, 16GB recommended
- **Storage:** 2GB for models and embeddings
- **Internet:** Required for LLM API calls
- **GPU:** Optional (speeds up embedding generation)

---

## 🎯 Key Features

### 1. Pathway Framework Integration (Track A)
- Document ingestion pipeline
- Chunking with overlap
- Vector store for semantic search
- Scalable to multiple large narratives

### 2. Multi-LLM Fallback
- Primary: OpenRouter (DeepSeek)
- Fallback: Groq (Llama 3.3)
- Emergency: Rule-based heuristics

### 3. Long Context Handling
- Chunking strategy: 500 chars + 200 overlap
- Semantic retrieval: Only relevant sections analyzed
- Efficient: Processes 100k+ word novels

### 4. Evidence-Based Reasoning
- Claim extraction from backstory
- Evidence gathering from narrative
- Parallel claim analysis
- Aggregated verdict with confidence

---

## 📞 Support

If you encounter issues:
1. Check `analysis.log` for detailed error messages
2. Verify API keys are correctly exported
3. Ensure data structure matches the format above
4. Review the Technical Report (Report.pdf) for methodology

---

## ⚖️ License

Submitted for Kharagpur Data Science Hackathon 2026.
All rights reserved by Team MasterMinds.