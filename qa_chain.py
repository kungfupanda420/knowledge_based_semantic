from transformers import AutoTokenizer, AutoModelForCausalLM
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
            
            # Try with quantization if RAM is limited
            try:
                _tokenizer = AutoTokenizer.from_pretrained(QA_MODEL, trust_remote_code=True)
                _model = AutoModelForCausalLM.from_pretrained(
                    QA_MODEL,
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None,
                    low_cpu_mem_usage=True
                )
            except:
                # Fallback to CPU with float32
                logger.warning("Falling back to CPU with float32")
                _tokenizer = AutoTokenizer.from_pretrained(QA_MODEL)
                _model = AutoModelForCausalLM.from_pretrained(QA_MODEL)
            
            _model.eval()
            
            # Log model size
            param_size = sum(p.numel() for p in _model.parameters()) / 1e6
            logger.info(f"Model loaded with {param_size:.1f}M parameters")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    return _tokenizer, _model

def generate_answer(question: str, context_chunks: list[str]) -> str:
    if not context_chunks:
        return "No relevant documents found."

    context = "\n\n".join(context_chunks)
    
    # Truncate context if too long
    max_context_length = 10000000
    if len(context) > max_context_length:
        context = context[:max_context_length] + "..."
        logger.info(f"Context truncated to {max_context_length} chars")

    prompt = f"""Based on the following context, please answer the question.

Context:
{context}

Question: {question}

Answer:"""

    try:
        tokenizer, model = get_qa_model()
        
        inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id
            )

        # Decode properly
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the answer part (remove the prompt)
        if prompt in answer:
            answer = answer.replace(prompt, "").strip()
        
        # Clean up any remaining artifacts
        answer = answer.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
        
        logger.info(f"Generated answer: {answer[:100]}...")
        
        return answer if answer else "I couldn't generate a proper answer."

    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        return f"Error generating answer: {str(e)}"