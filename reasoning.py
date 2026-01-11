"""
reasoning.py - Advanced Chain-of-Thought Reasoning
Kharagpur Data Science Hackathon 2026
"""

import logging
import json
import asyncio
import re
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class Claim:
    text: str
    category: str  
    importance: float  

class ConsistencyReasoner:
    """
    Performs deep reasoning to detect narrative inconsistencies.
    """
    
    def __init__(self, llm_manager, pathway_store=None):
        self.llm_manager = llm_manager
        self.doc_store = pathway_store
    
    async def analyze_consistency(
        self,
        narrative_text: str,
        backstory: str,
        narrative_id: str
    ) -> Tuple[int, str, Dict[str, Any]]:
        """
        Main entry point: Analyzes consistency between narrative and backstory.
        Returns: (prediction, rationale, metadata)
        """
        logger.info(f"Analyzing consistency for narrative {narrative_id}")
        
        # 1. Extract claims from backstory
        claims = await self._extract_claims(backstory)
        if not claims:
            return 1, "No verifiable claims found in backstory.", {"confidence": 0.5}
            
        # 2. Retrieve evidence for each claim
        evidence_map = await self._gather_evidence(claims, narrative_id, narrative_text)
        
        # 3. Analyze each claim against evidence
        claim_analyses = await self._analyze_claims_parallel(claims, evidence_map)
        
        # 4. Aggregate results into final verdict
        prediction, rationale, metadata = self._aggregate_verdict(claim_analyses)
        
        return prediction, rationale, metadata

    async def _extract_claims(self, text: str) -> List[Claim]:
        """Extract atomic verifiable claims from backstory text."""
        prompt = f"""
        Break down the following backstory into atomic, verifiable claims.
        Focus on: specific events, dates, character relationships, and statuses (dead/alive).
        
        Backstory: "{text}"
        
        Return strictly a JSON list of objects:
        [{{"text": "claim text", "category": "category", "importance": 0.0-1.0}}]
        """
        
        try:
            response, _ = await self.llm_manager.generate_with_fallback(
                prompt, 
                system_prompt="You are a precise fact extractor. Output strictly JSON."
            )
            data = self._clean_json(response)
            
            
            if isinstance(data, dict):
                data = [data]
            
            return [Claim(**item) for item in data if isinstance(item, dict) and 'text' in item]
        except Exception as e:
            logger.error(f"Failed to extract claims: {e}")
            # Fallback: simple sentence splitting
            sentences = [s.strip() for s in text.split('.') if len(s) > 10]
            return [Claim(s, "general", 0.5) for s in sentences]

    async def _gather_evidence(
        self, 
        claims: List[Claim], 
        narrative_id: str,
        full_text: str
    ) -> Dict[str, str]:
        """Retrieve relevant context for each claim."""
        evidence_map = {}
        
        # ---------------------------------------------------------
        # MANDATORY PATHWAY USAGE SECTION
        # ---------------------------------------------------------
        if self.doc_store:
            for claim in claims:
                try:
                    results = await self.doc_store.search(
                        query=claim.text,
                        k=10  
                    )
                    
                    extracted_texts = []
                    for r in results:
                        if isinstance(r, dict):
                            source = r.get("metadata", {}).get("source") or r.get("source")
                            text_content = r.get("text")
                        else:
                           
                            metadata = getattr(r, "metadata", {})
                            source = metadata.get("source") if metadata else None
                            text_content = getattr(r, "text", str(r))

                        
                        if source and str(source) != str(narrative_id):
                            continue
                            
                        extracted_texts.append(text_content)
                    
                    
                    final_evidence = extracted_texts[:5]
                    evidence_map[claim.text] = "\n".join(final_evidence)
                    
                except Exception as e:
                    logger.warning(f"Pathway Search failed for claim '{claim.text[:30]}...': {e}")
                    evidence_map[claim.text] = ""
        else:
            
            logger.warning("Pathway doc_store not found. Falling back to simple search.")
            lines = full_text.split('\n')
            for claim in claims:
                words = [w for w in claim.text.split() if len(w) > 4]
                relevant_lines = [line for line in lines if any(w in line for w in words)]
                evidence_map[claim.text] = "\n".join(relevant_lines[:5])
                
        return evidence_map

    async def _analyze_claims_parallel(
        self, 
        claims: List[Claim], 
        evidence_map: Dict[str, str]
    ) -> List[Dict[str, Any]]:
        """Check all claims in parallel."""
        tasks = []
        for claim in claims:
            evidence = evidence_map.get(claim.text, "")
            tasks.append(self._analyze_single_claim(claim, evidence))
        
        
        semaphore = asyncio.Semaphore(5)
        async def bounded_analyze(task):
            async with semaphore:
                return await task
                
        results = await asyncio.gather(*[bounded_analyze(task) for task in tasks])
        return [r for r in results if r is not None]

    async def _analyze_single_claim(self, claim: Claim, evidence: str) -> Optional[Dict[str, Any]]:
        """Analyze a single claim against evidence."""
        if not evidence:
            return {"verdict": "unknown", "confidence": 0.0, "claim": claim.text}
            
        prompt = f"""
        Analyze if the claim contradicts the narrative evidence.
        
        Claim: "{claim.text}"
        Evidence: "{evidence[:2000]}"...
        
        Is the claim supported, contradicted, or unknown based ONLY on the evidence?
        If contradicted, explain strictly why.
        
        Return JSON:
        {{
            "verdict": "support" | "contradiction" | "unknown",
            "confidence": 0.0-1.0,
            "reasoning": "explanation"
        }}
        """
        
        try:
            response, provider = await self.llm_manager.generate_with_fallback(prompt)
            result = self._clean_json(response)
            
            if not isinstance(result, dict):
                result = result[0] if result else {}

            result["claim"] = claim.text
            result["importance"] = claim.importance
            return result
        except Exception as e:
            logger.error(f"Failed to analyze claim: {e}")
            return None

    def _aggregate_verdict(self, analyses: List[Dict[str, Any]]) -> Tuple[int, str, Dict[str, Any]]:
        """
        Logic to decide final 0 (Inconsistent) or 1 (Consistent).
        """
        contradictions = [a for a in analyses if a.get("verdict") == "contradiction" and a.get("confidence", 0) > 0.6]
        supports = [a for a in analyses if a.get("verdict") == "support" and a.get("confidence", 0) > 0.6]
        
        
        metadata = {
            "num_claims": len(analyses),
            "contradictions_found": len(contradictions),
            "supports_found": len(supports),
            "confidence": 0.0
        }
        
        if contradictions:
           
            top_conflict = sorted(contradictions, key=lambda x: x.get("importance", 0), reverse=True)[0]
            prediction = 0
            rationale = f"Contradiction found: {top_conflict.get('reasoning', 'No reasoning provided')}"
            metadata["confidence"] = top_conflict.get("confidence", 0.8)
        else:
            
            prediction = 1
            if supports:
                rationale = f"Consistent. Verified {len(supports)} claims against narrative."
                avg_conf = sum(s.get("confidence", 0) for s in supports) / len(supports)
                metadata["confidence"] = avg_conf
            else:
                rationale = "Consistent (No contradictions found, but limited evidence)."
                metadata["confidence"] = 0.5
                
        return prediction, rationale, metadata

    def _clean_json(self, response: str) -> Any:
        """
        Robust JSON cleaner. Handles Lists [] and Dicts {} and cleans extra text.
        """
        if "```" in response:
            pattern = r"```(?:json)?\s*(.*?)\s*```"
            match = re.search(pattern, response, re.DOTALL)
            if match:
                response = match.group(1)

        response = response.strip()
        
        try:
            list_start = response.find('[')
            list_end = response.rfind(']')
            dict_start = response.find('{')
            dict_end = response.rfind('}')
            
            is_list = list_start != -1 and list_end != -1
            is_dict = dict_start != -1 and dict_end != -1
            
            if is_list and (not is_dict or list_start < dict_start):
                return json.loads(response[list_start:list_end+1])
            elif is_dict:
                return json.loads(response[dict_start:dict_end+1])
            else:
                return json.loads(response)
                
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON parsing failed: {str(e)}")
