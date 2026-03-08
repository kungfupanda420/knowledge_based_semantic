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
            logger.info(f"Loading Qwen model: {QA_MODEL}")
            
            # Load tokenizer and model
            _tokenizer = AutoTokenizer.from_pretrained(QA_MODEL, trust_remote_code=True)
            _model = AutoModelForCausalLM.from_pretrained(
                QA_MODEL,
                trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            _model.eval()
            
            if torch.cuda.is_available():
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
    if len(context) > 3000:
        context = context[:3000] + "..."

    # Qwen chat format
    messages = [
        {"role": "system", "content": "You are a knowledgeable AI assistant. Answer questions based on the provided context."},
        {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"}
    ]
    
    try:
        tokenizer, model = get_qa_model()
        
        # Apply chat template
        prompt = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1
            )

        # Decode and extract only the new tokens (remove the prompt)
        full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the answer part (after the last "Answer:")
        if "Answer:" in full_output:
            answer = full_output.split("Answer:")[-1].strip()
        else:
            answer = full_output[len(prompt):].strip()
        
        logger.info(f"Generated answer: {answer[:100]}...")
        
        return answer if answer else "I couldn't generate a proper answer."

    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        return f"Error generating answer: {str(e)}"