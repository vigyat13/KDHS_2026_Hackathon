"""
main.py -Kharagpur Data Science Hackathon 2026
Combines Pathway ingestion, multi-LLM fallback, and advanced reasoning
"""

import asyncio
import os
import sys
import logging
from pathlib import Path
import pandas as pd
from typing import List, Dict, Any
import json
from tqdm.asyncio import tqdm_asyncio
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


from llm_fallback import LLMFallbackManager, OPTIMIZED_CONFIG
from reasoning import ConsistencyReasoner
from ingestion import PathwayDocumentStore  


class NarrativeConsistencyAnalyzer:
    """
    Main orchestrator for the narrative consistency analysis pipeline.
    """
    
    def __init__(self, data_dir: str, use_pathway: bool = True):
        self.data_dir = Path(data_dir)
        self.use_pathway = use_pathway
        logger.info("Initializing LLM fallback manager...")
        self.llm_manager = LLMFallbackManager()
        self.doc_store = None
        if use_pathway:
            try:
                logger.info("Initializing Pathway document store...")
                self.doc_store = PathwayDocumentStore(
                    chunk_size=OPTIMIZED_CONFIG["chunk_size"],
                    overlap=OPTIMIZED_CONFIG["overlap"]
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Pathway: {e}. Continuing without it.")
                self.use_pathway = False
        
        
        self.reasoner = ConsistencyReasoner(
            llm_manager=self.llm_manager,
            pathway_store=self.doc_store
        )
        
        # Load data
        self.train_data = None
        self.test_data = None
        self._load_data()
    
    def _load_data(self):
        """Load train and test datasets."""
        logger.info("Loading datasets...")
        
        try:
            self.train_data = pd.read_csv(self.data_dir / "train.csv")
            logger.info(f"Loaded {len(self.train_data)} training examples")
        except Exception as e:
            logger.warning(f"Could not load train.csv: {e}")
        
        try:
            self.test_data = pd.read_csv(self.data_dir / "test.csv")
            logger.info(f"Loaded {len(self.test_data)} test examples")
        except Exception as e:
            logger.error(f"Could not load test.csv: {e}")
            raise
    
    def _load_narrative(self, book_name: str) -> str:
        """
        Load a narrative text file by book name.
        Handles: "The Count of Monte Cristo" -> "The Count of Monte Cristo.txt"
        """
        
        narrative_path = self.data_dir / "narratives" / f"{book_name}.txt"
        
        if not narrative_path.exists():
            
            narrative_path = self.data_dir / "narratives" / book_name
        
        if not narrative_path.exists():
            raise FileNotFoundError(f"Narrative not found: {book_name}")
        
        logger.info(f"Loading narrative: {narrative_path.name}")
        with open(narrative_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    async def ingest_narratives(self, book_names: List[str]):
        """
        Ingest all narratives into Pathway vector store.
        This speeds up retrieval during analysis.
        """
        if not self.use_pathway:
            logger.info("Pathway disabled, skipping ingestion")
            return
        
        logger.info(f"Ingesting {len(book_names)} narratives into Pathway...")
        
        for book_name in tqdm_asyncio(book_names, desc="Ingesting"):
            try:
                narrative_text = self._load_narrative(book_name)
                
                await self.doc_store.ingest_document(
                    text=narrative_text,
                    document_id=book_name,
                    metadata={"source": book_name, "type": "narrative"}
                )
                
            except Exception as e:
                logger.error(f"Failed to ingest {book_name}: {e}")
        
        logger.info("Ingestion complete")
    
    async def analyze_single_example(
        self,
        row: pd.Series,
        ground_truth: int = None
    ) -> Dict[str, Any]:
        """
        Analyze a single narrative-backstory pair.
        Handles the actual CSV format: id, book_name, char, caption, content
        
        Returns:
            Dictionary with prediction, rationale, and metadata
        """
        
        start_time = time.time()
        
        try:
            
            story_id = row['id']
            book_name = row['book_name']  
            character = row['char']  
            caption = row.get('caption', '')  
            backstory_content = row['content']  
            
            logger.info(f"Processing ID {story_id}: {book_name} - {character}")
            
            
            narrative_text = self._load_narrative(book_name)
            backstory = backstory_content
            
            logger.info(f"  Narrative: {len(narrative_text):,} chars, Backstory: {len(backstory):,} chars")
            
            
            prediction, rationale, metadata = await self.reasoner.analyze_consistency(
                narrative_text=narrative_text,
                backstory=backstory,
                narrative_id=book_name  
            )
                 
            elapsed = time.time() - start_time
            
            result = {
                "story_id": story_id,
                "prediction": prediction,
                "rationale": rationale,
                "book_name": book_name,
                "character": character,
                "confidence": metadata["confidence"],
                "num_claims": metadata["num_claims"],
                "contradictions": metadata["contradictions_found"],
                "supports": metadata["supports_found"],
                "processing_time": elapsed,
                "success": True
            }
            
            if ground_truth is not None:
                result["ground_truth"] = ground_truth
                result["correct"] = (prediction == ground_truth)
            
            logger.info(f"✓ ID {story_id}: prediction={prediction}, confidence={metadata['confidence']:.2f}, time={elapsed:.1f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"✗ Failed to analyze row {row.get('id', 'unknown')}: {e}", exc_info=True)
            return {
                "story_id": row.get('id', -1),
                "prediction": 1,  
                "rationale": f"Analysis failed: {str(e)}",
                "confidence": 0.3,
                "success": False,
                "error": str(e)
            }
    
    async def analyze_dataset(
        self,
        dataset: pd.DataFrame,
        has_labels: bool = False,
        max_examples: int = None
    ) -> List[Dict[str, Any]]:
        """
        Analyze entire dataset with controlled parallelism.
        """
        
        if max_examples:
            dataset = dataset.head(max_examples)
        
        logger.info(f"Analyzing {len(dataset)} examples...")
        
    
        tasks = []
        for _, row in dataset.iterrows():
            ground_truth = row.get('label') if has_labels else None
            task = self.analyze_single_example(row, ground_truth)
            tasks.append(task)
        
        
        semaphore = asyncio.Semaphore(3)  
        
        async def bounded_analyze(task):
            async with semaphore:
                return await task
        
        results = await tqdm_asyncio.gather(
            *[bounded_analyze(task) for task in tasks],
            desc="Analyzing"
        )
        
        return results
    
    def save_results(self, results: List[Dict[str, Any]], output_path: str):
        """Save results to CSV in required format."""
        
        df = pd.DataFrame([
            {
                "story_id": r["story_id"],
                "prediction": r["prediction"],
                "rationale": r["rationale"]
            }
            for r in results
        ])
        
        df.to_csv(output_path, index=False)
        logger.info(f"Results saved to {output_path}")
        
        
        detailed_path = output_path.replace('.csv', '_detailed.json')
        with open(detailed_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Detailed results saved to {detailed_path}")
    
    def evaluate_results(self, results: List[Dict[str, Any]]):
        """Evaluate results if ground truth is available."""
        
        results_with_truth = [r for r in results if "ground_truth" in r and r["success"]]
        
        if not results_with_truth:
            logger.warning("No ground truth available for evaluation")
            return
        
        correct = sum(1 for r in results_with_truth if r["correct"])
        total = len(results_with_truth)
        accuracy = correct / total
        
        
        high_conf = [r for r in results_with_truth if r["confidence"] > 0.7]
        if high_conf:
            high_conf_accuracy = sum(1 for r in high_conf if r["correct"]) / len(high_conf)
        else:
            high_conf_accuracy = 0
        
        logger.info("=" * 60)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 60)
        logger.info(f"Overall Accuracy: {accuracy:.2%} ({correct}/{total})")
        logger.info(f"High Confidence Accuracy (>0.7): {high_conf_accuracy:.2%} ({len(high_conf)} examples)")
        
        
        success_rate = sum(1 for r in results if r["success"]) / len(results)
        logger.info(f"Success Rate: {success_rate:.2%}")
        
        
        avg_time = sum(r.get("processing_time", 0) for r in results if r["success"]) / sum(1 for r in results if r["success"])
        logger.info(f"Average Processing Time: {avg_time:.1f}s per example")
        logger.info("=" * 60)


async def main():
    """Main entry point."""
    
    print("""
╔═══════════════════════════════════════════════════════════════╗
║   KHARAGPUR DATA SCIENCE HACKATHON 2026                       ║
║   Narrative Consistency Analysis Pipeline                     ║
╚═══════════════════════════════════════════════════════════════╝
""")
    
    
    required_keys = ["OPENROUTER_API_KEY", "GROQ_API_KEY"]
    present_keys = [k for k in required_keys if os.getenv(k)]
    
    if not present_keys:
        print(f"⚠️  Warning: No API keys found! Please check your .env or export keys.")
        print("   Required: OPENROUTER_API_KEY or GROQ_API_KEY")
        print()
    
    
    data_dir = "data"  
    analyzer = NarrativeConsistencyAnalyzer(
        data_dir=data_dir,
        use_pathway=True
    )
    
    
    if analyzer.use_pathway and analyzer.doc_store:
        
        try:
            unique_books = analyzer.test_data['book_name'].unique().tolist()
            logger.info(f"Found {len(unique_books)} unique books to ingest")
            await analyzer.ingest_narratives(unique_books)
        except Exception as e:
            logger.warning(f"Could not ingest narratives: {e}")
    
    
    logger.info("Starting test set analysis...")
    
    
    
    if analyzer.test_data is not None:
        results = await analyzer.analyze_dataset(analyzer.test_data, has_labels=False)
        
        
        output_path = "results.csv"
        analyzer.save_results(results, output_path)
    
   
    if analyzer.train_data is not None:
        logger.info("Evaluating on training set (sample)...")
        train_results = await analyzer.analyze_dataset(
            analyzer.train_data,
            has_labels=True,
            max_examples=10  # Sample for validation
        )
        analyzer.evaluate_results(train_results)
    
    print(f"""
╔═══════════════════════════════════════════════════════════════╗
║   ANALYSIS COMPLETE!                                          ║
║   Results saved                                               ║
╚═══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    asyncio.run(main())