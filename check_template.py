import requests
from transformers import AutoTokenizer
msgs=[{'role':'system','content':'You are a helpful assistant.'},{'role':'user','content':'Hello'}]
t=AutoTokenizer.from_pretrained('models/Llama-3.2-1B-Instruct')
hf=t.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False)
s='http://localhost:8080'
p=requests.post(s+'/apply-template',json={'messages':msgs}).json()['prompt']
ll=requests.post(s+'/tokenize',json={'content':p,'add_special':True,'parse_special':True}).json()['tokens']
print(len(hf),len(ll),hf==ll)
print(hf[:3],ll[:3])
