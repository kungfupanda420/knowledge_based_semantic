from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from config import QA_MODEL
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_tokenizer = None
_model = None

def get_qa_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        try:
            logger.info(f"Loading model: {QA_MODEL}")
            _tokenizer = AutoTokenizer.from_pretrained(QA_MODEL)
            _model = AutoModelForSeq2SeqLM.from_pretrained(QA_MODEL)
            _model.eval()
            if torch.cuda.is_available():
                _model = _model.cuda()
                logger.info("Model loaded on GPU")
            else:
                logger.info("Model loaded on CPU")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    return _tokenizer, _model

def generate_answer(question: str, context_chunks: list[str]) -> str:
    if not context_chunks:
        return "No relevant documents found."

    context = "\n\n".join(context_chunks)
    # Truncate context if too long (optional, but helps with long documents)
    if len(context) > 3000:
        context = context[:3000] + "..."

    prompt = f"""Answer the following question based on the provided context. If you cannot find the answer in the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""

    try:
        tokenizer, model = get_qa_model()
        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                num_beams=4,
                temperature=0.1,
                do_sample=False,
                early_stopping=True
            )

        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer.strip()

    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        return f"Error generating answer: {str(e)}"