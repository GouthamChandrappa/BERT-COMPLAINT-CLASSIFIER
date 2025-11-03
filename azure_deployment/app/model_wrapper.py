import asyncio
import logging
from BERT_ccdataset import BERTComplaintClassifier

logger = logging.getLogger(__name__)

class ComplaintClassifierWrapper:
    def __init__(self):
        self.model = None
        self.is_loaded = False
        self.model_path = "./models/bert_model"  # Your model path
    
    async def load(self):
        """Load model asynchronously"""
        if self.is_loaded:
            return
        
        logger.info("Loading BERT model...")
        loop = asyncio.get_event_loop()
        
        def _load():
            self.model = BERTComplaintClassifier()
            self.model.load_model(self.model_path)
            return self.model
        
        try:
            self.model = await loop.run_in_executor(None, _load)
            self.is_loaded = True
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise e
    
    async def predict(self, text: str):
        """Async prediction wrapper"""
        if not self.is_loaded:
            await self.load()
        
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, self.model.predict, text)
        return result
    
    async def predict_batch(self, texts):
        """Async batch prediction"""
        if not self.is_loaded:
            await self.load()
        
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(None, self.model.predict_batch, texts)
        return results