"""Export synthetic evidence-grounded chat examples for an optional LoRA experiment.
This is a toy dataset, not a substitute for a reviewed domain SFT corpus.
"""
import json
from pathlib import Path

def main():
    docs=json.loads(Path('data/policies.json').read_text()); out=Path('artifacts/sft');out.mkdir(parents=True,exist_ok=True)
    for name,items in [('train',docs[:8]),('heldout',docs[8:])]:
        with (out/f'{name}.jsonl').open('w') as f:
            for d in items:
                for question in [f'Explain the {d["title"].lower()} policy.',f'What are the requirements for {d["title"].lower()}?']:
                    messages=[{'role':'system','content':'Use only provided evidence; cite the policy ID.'},{'role':'user','content':f'Question: {question}\nEvidence: [{d["id"]}] {d["text"]}'},{'role':'assistant','content':f'{d["text"]} [{d["id"]}]'}]
                    f.write(json.dumps({'messages':messages})+'\n')
    print('Exported 16 training and 4 held-out examples (split by policy). Expand and review before real fine-tuning.')
if __name__=='__main__':main()
