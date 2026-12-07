"""Optional LoRA SFT starter; requires optional dependencies and a model with chat template.
Not executed in the delivered environment; this toy dataset cannot establish model quality.
"""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--epochs',type=int,default=1);p.add_argument('--qlora',action='store_true');args=p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,Trainer,TrainingArguments,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    tokenizer=AutoTokenizer.from_pretrained(args.model); tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
    if args.qlora:
        if not torch.cuda.is_available():raise RuntimeError('QLoRA starter requires a supported CUDA GPU and bitsandbytes.')
        model=AutoModelForCausalLM.from_pretrained(args.model,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16),device_map={'':0});model=prepare_model_for_kbit_training(model)
    else:model=AutoModelForCausalLM.from_pretrained(args.model)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules='all-linear',task_type='CAUSAL_LM',lora_dropout=.05))
    class Chats(Dataset):
        def __init__(self,path):self.items=[json.loads(x)['messages'] for x in Path(path).read_text().splitlines()]
        def __len__(self):return len(self.items)
        def __getitem__(self,i):
            messages=self.items[i]; prefix=tokenizer.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True); full=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=False)
            if full[:len(prefix)]!=prefix:raise ValueError('Chat template prefix mismatch; adapt masking to this model.')
            if len(full)>1024:raise ValueError('Example too long; increase limit after checking model context.')
            labels=[-100]*len(prefix)+full[len(prefix):]; return {'input_ids':full,'attention_mask':[1]*len(full),'labels':labels}
    def collate(rows):
        n=max(len(x['input_ids']) for x in rows); return {k:torch.tensor([r[k]+[(-100 if k=='labels' else tokenizer.pad_token_id if k=='input_ids' else 0)]*(n-len(r[k])) for r in rows]) for k in ('input_ids','attention_mask','labels')}
    training=TrainingArguments(output_dir='artifacts/lora',num_train_epochs=args.epochs,per_device_train_batch_size=1,gradient_accumulation_steps=4,learning_rate=2e-4,logging_steps=1,report_to='none',save_strategy='no')
    trainer=Trainer(model=model,args=training,train_dataset=Chats('artifacts/sft/train.jsonl'),eval_dataset=Chats('artifacts/sft/heldout.jsonl'),data_collator=collate);trainer.train();print(trainer.evaluate());model.save_pretrained('artifacts/lora/adapter');tokenizer.save_pretrained('artifacts/lora/adapter')
if __name__=='__main__':main()
