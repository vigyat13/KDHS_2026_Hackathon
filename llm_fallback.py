"""
Multi-Model Fallback System
Kharagpur Data Science Hackathon 2026

This implements a robust LLM strategy with:
1. Primary: OpenRouter (DeepSeek/Claude) - High performance
2. Fallback: Groq (Llama 3) - Extremely fast
3. Emergency: Rule-based heuristics
"""

import os
import time
from typing import List, Dict, Any, Optional, Tuple
import json
from dataclasses import dataclass
from enum import Enum
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelProvider(Enum):
    OPENROUTER = "openrouter"
    GROQ = "groq"
    FALLBACK = "fallback"


@dataclass
class ModelConfig:
    provider: ModelProvider
    model_name: str
    api_key: Optional[str]
    max_tokens: int
    temperature: float
    rate_limit_per_minute: int
    timeout: int


class LLMFallbackManager:
    """
    Manages multiple LLM providers with automatic fallback.
    Optimized for narrative consistency checking.
    """
    
    def __init__(self):
        self.models = self._initialize_models()
        self.request_counts = {model: [] for model in ModelProvider}
        self.current_model_index = 0
        
    def _initialize_models(self) -> List[ModelConfig]:
        """
        Initialize model configurations in priority order.
        Only includes models with valid API keys.
        """
        models = []
        
        # PRIMARY: OpenRouter (Access to best models)
        if os.getenv("OPENROUTER_API_KEY"):
            models.append(ModelConfig(
                provider=ModelProvider.OPENROUTER,
                model_name="deepseek/deepseek-chat",  #
                api_key=os.getenv("OPENROUTER_API_KEY"),
                max_tokens=8000,
                temperature=0.1,
                rate_limit_per_minute=200,
                timeout=120
            ))
            logger.info("✓ OpenRouter configured (Primary)")
        
        # FALLBACK: Groq (Very fast inference, free tier: 30 RPM)
        if os.getenv("GROQ_API_KEY"):
            models.append(ModelConfig(
                provider=ModelProvider.GROQ,
                model_name="llama-3.3-70b-versatile",
                api_key=os.getenv("GROQ_API_KEY"),
                max_tokens=8000,
                temperature=0.1,
                rate_limit_per_minute=30,
                timeout=30
            ))
            logger.info("✓ Groq configured (Fallback)")
        
        if not models:
            logger.error("❌ No LLM providers configured! Add API keys to .env")
            raise RuntimeError("No LLM providers available")
        
        logger.info(f"✓ Initialized {len(models)} LLM provider(s)")
        return models
    
    def _check_rate_limit(self, model: ModelConfig) -> bool:
        """Check if we're within rate limits for a model."""
        current_time = time.time()
        # Clean old requests (older than 1 minute)
        self.request_counts[model.provider] = [
            t for t in self.request_counts[model.provider]
            if current_time - t < 60
        ]
        
        return len(self.request_counts[model.provider]) < model.rate_limit_per_minute
    
    def _record_request(self, model: ModelConfig):
        """Record a request timestamp."""
        self.request_counts[model.provider].append(time.time())
    
    async def generate_with_fallback(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_retries: int = 3
    ) -> Tuple[str, ModelProvider]:
        """
        Generate text with automatic fallback to next available model.
        
        Returns: (response_text, provider_used)
        """
        for model in self.models:
            if not self._check_rate_limit(model):
                logger.warning(f"Rate limit reached for {model.provider.value}, trying next model")
                continue
            
            for attempt in range(max_retries):
                try:
                    self._record_request(model)
                    
                    if model.provider == ModelProvider.OPENROUTER:
                        response = await self._call_openrouter(prompt, system_prompt, model)
                    elif model.provider == ModelProvider.GROQ:
                        response = await self._call_groq(prompt, system_prompt, model)
                    else:
                        continue
                    
                    logger.info(f"✓ Success with {model.provider.value}")
                    return response, model.provider
                    
                except Exception as e:
                    logger.warning(f"Attempt {attempt + 1} failed for {model.provider.value}: {str(e)}")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)  
                    continue
        
        
        logger.error("All LLM providers failed, using rule-based fallback")
        return self._rule_based_fallback(prompt), ModelProvider.FALLBACK
    
    async def _call_openrouter(self, prompt: str, system_prompt: Optional[str], config: ModelConfig) -> str:
        """Call OpenRouter API (unified interface for multiple models)."""
        import aiohttp
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/vigyat13/hackathon", 
            "X-Title": "Narrative Consistency Analyzer"  
        }
        
        payload = {
            "model": config.model_name,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=config.timeout)
            ) as response:
                result = await response.json()
                
                if "error" in result:
                    raise Exception(f"OpenRouter error: {result['error']}")
                
                return result["choices"][0]["message"]["content"]
    
    async def _call_groq(self, prompt: str, system_prompt: Optional[str], config: ModelConfig) -> str:
        """Call Groq API."""
        from groq import AsyncGroq
        
        client = AsyncGroq(api_key=config.api_key)
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        completion = await client.chat.completions.create(
            model=config.model_name,
            messages=messages,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout
        )
        
        return completion.choices[0].message.content
    
    def _rule_based_fallback(self, prompt: str) -> str:
        """
        Emergency rule-based system when all LLMs fail.
        Returns a conservative response based on heuristics.
        """
        logger.warning("Using rule-based fallback - all LLMs failed")
        
        
        contradiction_keywords = [
            "impossible", "contradicts", "inconsistent", "violates",
            "cannot", "never", "mutually exclusive", "conflict"
        ]
        
        support_keywords = [
            "consistent", "aligns", "supports", "matches",
            "compatible", "coherent", "logical", "plausible"
        ]
        
        prompt_lower = prompt.lower()
        
        contradiction_count = sum(1 for kw in contradiction_keywords if kw in prompt_lower)
        support_count = sum(1 for kw in support_keywords if kw in prompt_lower)
        
        
        if contradiction_count > support_count:
            verdict = "contradiction"
            confidence = 0.4
        else:
            verdict = "support"
            confidence = 0.5
        
        
        if "extract" in prompt_lower or "claims" in prompt_lower:
            return json.dumps([{
                "text": "Unable to extract claims - LLM unavailable",
                "category": "unknown",
                "importance": 0.5
            }])
        
       
        return json.dumps({
            "verdict": verdict,
            "confidence": confidence,
            "reasoning": "Rule-based analysis (LLM unavailable)",
            "key_evidence": "N/A"
        })


# OPTIMIZED PARAMETERS 
OPTIMIZED_CONFIG = {
    
    "max_claims": 20,  
    
    # Retrieval parameters
    "retrieval_k": 15,  
    "rerank_top_k": 5,  # Keep only most relevant after reranking
    
    # Chunking strategy
    "chunk_size": 500,  
    "overlap": 200,  
    
    # Violation detection
    "violation_threshold": 3,  
    "confidence_threshold": 0.7,  
    
    # Batch processing
    "batch_size": 5,  
    "use_parallel": True,  
    
    # Pathway integration
    "use_pathway_vectorstore": True,
    "pathway_cache_enabled": True,
}
