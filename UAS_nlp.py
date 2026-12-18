# -*- coding: utf-8 -*-
"""UAS Advanced NLP: Asisten QA Domain-Spesifik UU Pelindungan Data Pribadi.
Nama: Noviaranny Islamiaty  NIM: 251012000010

Versi skrip Python dari UAS_nlp.ipynb (isi dan urutan sama).
Jalankan: letakkan data.csv di folder yang sama, lalu  python UAS_nlp.py
Bagian mT5, LLM zero/few-shot, LoRA, dan Ollama hanya berjalan bila ada GPU (Google Colab).
"""
import subprocess, torch
try:
    from IPython.display import display
except ImportError:
    display = print
import pandas as _pd
_pd.set_option('display.width', 200); _pd.set_option('display.max_columns', 20); _pd.set_option('display.max_colwidth', 60)
RUN_COLAB = torch.cuda.is_available()   # bagian Transformer/LLM/Ollama membutuhkan GPU


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)



# # UAS Advanced NLP – Asisten QA Domain-Spesifik (Individu)
# Nama: Noviaranny Islamiaty  NIM: 251012000010  Domain: Konsultasi UU Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP)
#
# Alur: Data → Baseline seq2seq (RNN/GRU/LSTM) → Transformer → LoRA LLM → Ollama → Evaluasi


# ## 0. Setup


# %% sel 2
if RUN_COLAB:
    display(sh('pip -q install datasets transformers peft trl accelerate bitsandbytes evaluate rouge_score sacrebleu bert_score sentencepiece'))


# %% sel 3
import random, time, torch, torch.nn as nn, numpy as np, pandas as pd
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device='cuda' if torch.cuda.is_available() else 'cpu'; display(device)


# ## 1. Data
# CSV dengan kolom `question`, `answer` (minimal 500 pasang untuk versi individu).


# %% sel 5
df=pd.read_csv('data.csv').dropna().drop_duplicates()
df['question']=df['question'].str.strip(); df['answer']=df['answer'].str.strip()
df=df.sample(frac=1,random_state=SEED).reset_index(drop=True)
n=len(df); tr=df[:int(.8*n)]; va=df[int(.8*n):int(.9*n)]; te=df[int(.9*n):]
display(len(tr),len(va),len(te))


# ## 2. Baseline seq2seq (RNN / GRU / LSTM)
# Sesuai arahan dosen, dipakai dua metode: RNN dan GRU. Jumlah epoch (60) dipilih dari ROUGE-L data validasi, karena dengan 10 epoch model belum selesai belajar.


# %% sel 7
from collections import Counter
def tok(s): return s.lower().split()
def build_vocab(texts,maxv=8000):
    c=Counter(w for t in texts for w in tok(t))
    itos=['<pad>','<sos>','<eos>','<unk>']+[w for w,_ in c.most_common(maxv)]
    return {w:i for i,w in enumerate(itos)}, itos
vocab,itos=build_vocab(list(tr.question)+list(tr.answer))
def enc(s,L=40):
    ids=[vocab.get(w,3) for w in tok(s)][:L-2]
    return [1]+ids+[2]
def batchify(rows,L=40):
    q=[enc(r) for r in rows.question]; a=[enc(r) for r in rows.answer]
    pad=lambda xs:torch.tensor([x+[0]*(L-len(x)) for x in xs])
    return pad(q).to(device),pad(a).to(device)


# %% sel 8
class Seq2Seq(nn.Module):
    def __init__(s,V,cell='GRU',emb=128,hid=256):
        super().__init__()
        s.emb=nn.Embedding(V,emb,padding_idx=0)
        rnn={'RNN':nn.RNN,'GRU':nn.GRU,'LSTM':nn.LSTM}[cell]
        s.enc=rnn(emb,hid,batch_first=True); s.dec=rnn(emb,hid,batch_first=True)
        s.out=nn.Linear(hid,V)
    def forward(s,src,tgt):
        _,h=s.enc(s.emb(src))
        o,_=s.dec(s.emb(tgt[:,:-1]),h)
        return s.out(o)
def train(cell,epochs=10,bs=32):
    m=Seq2Seq(len(vocab),cell).to(device); opt=torch.optim.Adam(m.parameters(),1e-3)
    lf=nn.CrossEntropyLoss(ignore_index=0); t0=time.time(); hist=[]
    for ep in range(epochs):
        d=tr.sample(frac=1,random_state=ep)
        for i in range(0,len(d),bs):
            src,tgt=batchify(d[i:i+bs]); lo=m(src,tgt)
            loss=lf(lo.reshape(-1,lo.size(-1)),tgt[:,1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
    return m,hist,time.time()-t0
EPOCHS=60   # dipilih dari ROUGE-L data validasi (lihat sel 'Pemilihan jumlah epoch')
results={}; models={}
for c in ['RNN','GRU']:
    m,h,t=train(c,epochs=EPOCHS); results[c]=(h[-1],t); models[c]=m; print(c,h[-1],round(t,1),'s')


# **TODO (dikerjakan):** attention Bahdanau ditambahkan pada varian GRU, lalu fungsi decoding greedy dipakai untuk menghasilkan jawaban pada data uji.


# %% sel 10
class Attn(nn.Module):
    # atensi aditif Bahdanau: skor = v^T tanh(W_h h_enc + W_s s_dec)
    def __init__(s,hid):
        super().__init__(); s.Wh=nn.Linear(hid,hid,bias=False); s.Ws=nn.Linear(hid,hid); s.v=nn.Linear(hid,1,bias=False)
    def forward(s,q,H,mask):
        e=s.v(torch.tanh(s.Wh(H)+s.Ws(q).unsqueeze(1))).squeeze(-1).masked_fill(~mask,-1e9)
        a=torch.softmax(e,-1); return torch.bmm(a.unsqueeze(1),H).squeeze(1),a
class Seq2SeqAttn(nn.Module):
    def __init__(s,V,cell='GRU',emb=128,hid=256):
        super().__init__()
        s.emb=nn.Embedding(V,emb,padding_idx=0)
        rnn={'RNN':nn.RNN,'GRU':nn.GRU,'LSTM':nn.LSTM}[cell]
        s.enc=rnn(emb,hid,batch_first=True); s.dec=rnn(emb+hid,hid,batch_first=True)
        s.att=Attn(hid); s.out=nn.Linear(2*hid,V)
    def step(s,y,h,H,mask):
        q=h[0][-1] if isinstance(h,tuple) else h[-1]
        ctx,a=s.att(q,H,mask)
        o,h=s.dec(torch.cat([s.emb(y),ctx],-1).unsqueeze(1),h)
        return s.out(torch.cat([o.squeeze(1),ctx],-1)),h,a
    def forward(s,src,tgt):
        H,h=s.enc(s.emb(src)); mask=src!=0; outs=[]
        for t in range(tgt.size(1)-1):
            lo,h,_=s.step(tgt[:,t],h,H,mask); outs.append(lo)
        return torch.stack(outs,1)
def train_attn(cell,epochs=10,bs=32):
    m=Seq2SeqAttn(len(vocab),cell).to(device); opt=torch.optim.Adam(m.parameters(),1e-3)
    lf=nn.CrossEntropyLoss(ignore_index=0); t0=time.time(); hist=[]
    for ep in range(epochs):
        d=tr.sample(frac=1,random_state=ep)
        for i in range(0,len(d),bs):
            src,tgt=batchify(d[i:i+bs]); lo=m(src,tgt)
            loss=lf(lo.reshape(-1,lo.size(-1)),tgt[:,1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
    return m,hist,time.time()-t0
m,h,t=train_attn('GRU',epochs=EPOCHS); results['GRU+Attention']=(h[-1],t); models['GRU+Attention']=m; print('GRU+Attention',h[-1],round(t,1),'s')


# %% sel 11
@torch.no_grad()
def greedy(m,q,L=40):
    # decoding greedy: mulai dari <sos>, ambil token dengan peluang tertinggi sampai <eos>
    m.eval(); x=enc(q); src=torch.tensor([x+[0]*(L-len(x))]).to(device); y=torch.tensor([1]).to(device); ids=[]; att=[]
    if isinstance(m,Seq2SeqAttn):
        H,h=m.enc(m.emb(src)); mask=src!=0
    else:
        _,h=m.enc(m.emb(src))
    for _ in range(L):
        if isinstance(m,Seq2SeqAttn):
            lo,h,a=m.step(y,h,H,mask); att.append(a[0].tolist())
        else:
            o,h=m.dec(m.emb(y).unsqueeze(1),h); lo=m.out(o[:,0])
        y=lo.argmax(-1)
        if y.item()==2: break
        ids.append(y.item())
    return ' '.join(itos[i] for i in ids), att
@torch.no_grad()
def test_loss(m):
    m.eval(); lf=nn.CrossEntropyLoss(ignore_index=0,reduction='sum'); tot=n=0
    for i in range(0,len(te),32):
        src,tgt=batchify(te[i:i+32]); lo=m(src,tgt); y=tgt[:,1:]
        tot+=lf(lo.reshape(-1,lo.size(-1)),y.reshape(-1)).item(); n+=(y!=0).sum().item()
    return tot/n
PRED={}; INFO={}
for k,m in models.items():
    out=[]; t0=time.time(); ntok=0
    for q in te.question:
        p,_=greedy(m,q); out.append(p); ntok+=len(p.split())+1
    dt=time.time()-t0
    PRED[k]=out; INFO[k]={'loss':test_loss(m),'latensi_ms':1000*dt/len(te),'tok_s':ntok/dt}
    print(k,{a:round(b,3) for a,b in INFO[k].items()})
for q,r in list(zip(te.question,te.answer))[:3]:
    print('\nT:',q,'\n  acuan        :',r)
    for k in PRED: print(f'  {k:13s}:',PRED[k][list(te.question).index(q)])


# %% sel 12
# Pemilihan jumlah epoch: model baru dilatih 60 epoch, ROUGE-L data validasi dicatat tiap 10 epoch
from rouge_score import rouge_scorer
_sc=rouge_scorer.RougeScorer(['rougeL'])
def rouge_val(m): return float(np.mean([_sc.score(r,greedy(m,q)[0])['rougeL'].fmeasure for q,r in zip(va.question,va.answer)]))
def kurva(kelas,cell):
    torch.manual_seed(SEED); m=kelas(len(vocab),cell).to(device); opt=torch.optim.Adam(m.parameters(),1e-3)
    lf=nn.CrossEntropyLoss(ignore_index=0); hasil={}
    for ep in range(60):
        m.train(); d=tr.sample(frac=1,random_state=ep)
        for i in range(0,len(d),32):
            src,tgt=batchify(d[i:i+32]); lo=m(src,tgt); loss=lf(lo.reshape(-1,lo.size(-1)),tgt[:,1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep+1)%10==0: hasil[ep+1]=rouge_val(m)
    return hasil
KURVA=pd.DataFrame({'RNN':kurva(Seq2Seq,'RNN'),'GRU':kurva(Seq2Seq,'GRU'),'GRU+Attention':kurva(Seq2SeqAttn,'GRU')})
KURVA['jumlah']=KURVA.sum(axis=1); KURVA.index.name='epoch'; KURVA.to_csv('pemilihan_epoch.csv')
print('epoch dengan jumlah ROUGE-L validasi tertinggi:',KURVA['jumlah'].idxmax())
display(KURVA.round(3))


# %% sel 13
# Simpan model baseline untuk aplikasi demo (app_demo.py)
torch.save({'itos':itos,'models':{k:m.state_dict() for k,m in models.items()}},'model_baseline.pt')
print('tersimpan: model_baseline.pt')


# ## 3. Transformer (mT5 / IndoGPT kecil)


# %% sel 15
if RUN_COLAB:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
    from datasets import Dataset
    name='google/mt5-small'
    tk=AutoTokenizer.from_pretrained(name); t5=AutoModelForSeq2SeqLM.from_pretrained(name)
    def prep(b):
        x=tk(b['question'],max_length=128,truncation=True)
        x['labels']=tk(text_target=b['answer'],max_length=128,truncation=True)['input_ids']; return x
    dtr=Dataset.from_pandas(tr).map(prep,batched=True,remove_columns=list(tr.columns))
    dva=Dataset.from_pandas(va).map(prep,batched=True,remove_columns=list(va.columns))
    args=Seq2SeqTrainingArguments('t5_out',per_device_train_batch_size=8,learning_rate=3e-4,num_train_epochs=5,eval_strategy='epoch',save_strategy='no',fp16=False,report_to='none')
    display(Seq2SeqTrainer(model=t5,args=args,train_dataset=dtr,eval_dataset=dva,data_collator=DataCollatorForSeq2Seq(tk,t5)).train())


# %% sel 16
if RUN_COLAB:
    # prediksi mT5 pada data uji (greedy)
    t5.eval(); out=[]; t0=time.time(); ntok=0
    for q in te.question:
        x=tk(q,return_tensors='pt').to(t5.device)
        y=t5.generate(**x,max_new_tokens=128); ntok+=y.shape[1]; out.append(tk.decode(y[0],skip_special_tokens=True))
    dt=time.time()-t0
    PRED['Transformer (mT5)']=out; INFO['Transformer (mT5)']={'loss':float('nan'),'latensi_ms':1000*dt/len(te),'tok_s':ntok/dt}


# ## 4. Fine-tuning LLM dengan LoRA/QLoRA
# Ganti `base` dengan model kecil (1–3B) pilihan Anda. Dipakai Qwen2.5-1.5B-Instruct. Sebelum fine-tuning, model dasar diuji zero-shot dan few-shot.


# %% sel 18
if RUN_COLAB:
    # Uji LLM zero-shot dan few-shot (model dasar, sebelum LoRA)
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    base='Qwen/Qwen2.5-1.5B-Instruct'
    ltk=AutoTokenizer.from_pretrained(base)
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16)
    llm0=AutoModelForCausalLM.from_pretrained(base,quantization_config=bnb,device_map='auto')
    SYS='Anda adalah asisten tanya-jawab UU Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi. Jawab singkat dan akurat dalam bahasa Indonesia, sebutkan pasalnya.'
    SHOTS=tr.sample(3,random_state=SEED)
    def tanya_llm(q,shots=None):
        msg=[{'role':'system','content':SYS}]
        for _,r in ([] if shots is None else shots.iterrows()):
            msg+=[{'role':'user','content':r['question']},{'role':'assistant','content':r['answer']}]
        msg.append({'role':'user','content':q})
        ids=ltk.apply_chat_template(msg,add_generation_prompt=True,return_tensors='pt',return_dict=True)['input_ids'].to(llm0.device)
        y=llm0.generate(ids,max_new_tokens=128,do_sample=False)
        return ltk.decode(y[0,ids.shape[1]:],skip_special_tokens=True).strip(), y.shape[1]-ids.shape[1]
    for nama,sh in [('LLM zero-shot',None),('LLM few-shot',SHOTS)]:
        out=[]; t0=time.time(); ntok=0
        for q in te.question:
            p,k=tanya_llm(q,sh); out.append(p); ntok+=k
        dt=time.time()-t0
        PRED[nama]=out; INFO[nama]={'loss':float('nan'),'latensi_ms':1000*dt/len(te),'tok_s':ntok/dt}
    del llm0; display(torch.cuda.empty_cache())


# %% sel 19
if RUN_COLAB:
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig
    from trl import SFTTrainer, SFTConfig
    base='Qwen/Qwen2.5-1.5B-Instruct'
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16)
    ltk=AutoTokenizer.from_pretrained(base)
    llm=AutoModelForCausalLM.from_pretrained(base,quantization_config=bnb,device_map='auto')
    fmt=lambda r:{'text':f"### Pertanyaan:\n{r['question']}\n### Jawaban:\n{r['answer']}"+ltk.eos_token}
    dtr_l=Dataset.from_pandas(tr).map(fmt)
    lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules='all-linear',task_type='CAUSAL_LM')
    cfg=SFTConfig(output_dir='lora_out',num_train_epochs=3,per_device_train_batch_size=4,gradient_accumulation_steps=4,learning_rate=2e-4,logging_steps=10,report_to='none',dataset_text_field='text')
    tr_l=SFTTrainer(model=llm,args=cfg,train_dataset=dtr_l,peft_config=lora,processing_class=ltk)
    tr_l.train(); display(tr_l.model.save_pretrained('lora_adapter'))


# ## 5. Deployment dengan Ollama
# Gabungkan adapter, konversi ke GGUF (llama.cpp `convert_hf_to_gguf.py`), lalu buat Modelfile.


# %% sel 21
if RUN_COLAB:
    # Gabungkan adapter LoRA ke model dasar, lalu konversi ke GGUF
    import json
    from peft import PeftModel
    mg=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.float16)
    mg=PeftModel.from_pretrained(mg,'lora_adapter').merge_and_unload(); mg.save_pretrained('merged'); ltk.save_pretrained('merged')
    cf=json.load(open('merged/config.json'))   # transformers v5 menyimpan rope_theta di rope_parameters
    if 'rope_theta' not in cf and 'rope_parameters' in cf:
        cf['rope_theta']=cf['rope_parameters']['rope_theta']; json.dump(cf,open('merged/config.json','w'),indent=2)
    sh('git clone -q --depth 1 https://github.com/ggml-org/llama.cpp')
    sh('pip -q install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt')
    sh('python llama.cpp/convert_hf_to_gguf.py merged --outtype f16 --outfile model.gguf')
    sh('curl -fsSL https://ollama.com/install.sh | sh')
    import subprocess; subprocess.Popen(['ollama','serve']); display(time.sleep(8))


# %% sel 22
modelfile='''FROM ./model.gguf
TEMPLATE """### Pertanyaan:
{{ .Prompt }}
### Jawaban:
"""
SYSTEM "Anda adalah asisten tanya-jawab untuk domain UU Pelindungan Data Pribadi. Jawab singkat dan akurat dalam bahasa Indonesia."
PARAMETER temperature 0.3
PARAMETER num_ctx 2048
PARAMETER stop "###"
'''
display(open('Modelfile','w').write(modelfile))
# Terminal: ollama create asisten-uas -f Modelfile ; ollama run asisten-uas


# %% sel 23
if RUN_COLAB:
    sh('ollama create asisten-uas -f Modelfile --quantize q4_K_M')
    display(sh('ollama list'))


# %% sel 24
import requests
def ask(q,model='asisten-uas'):
    r=requests.post('http://localhost:11434/api/generate',json={'model':model,'prompt':q,'stream':False}).json()
    tps=r['eval_count']/(r['eval_duration']/1e9)
    return r['response'],tps


# %% sel 25
if RUN_COLAB:
    # LLM + LoRA yang dijalankan di Ollama: jawaban dan kecepatan (token/detik) untuk data uji
    out=[]; tps=[]; t0=time.time()
    for q in te.question:
        p,s=ask(q); out.append(p.split('###')[0].strip()); tps.append(s)
    dt=time.time()-t0
    PRED['LLM + LoRA (Ollama)']=out; INFO['LLM + LoRA (Ollama)']={'loss':float('nan'),'latensi_ms':1000*dt/len(te),'tok_s':float(np.mean(tps))}


# ## 6. Evaluasi


# %% sel 27
if RUN_COLAB:
    import evaluate
    rouge=evaluate.load('rouge'); bs=evaluate.load('bertscore')
    def evaluate_model(preds,refs):
        r=rouge.compute(predictions=preds,references=refs)
        b=bs.compute(predictions=preds,references=refs,lang='id')
        return {**r,'bertscore_f1':float(np.mean(b['f1']))}
    # preds = [ask(q)[0] for q in te.question]; evaluate_model(preds,list(te.answer))


# %% sel 28
# Tabel hasil. Di Colab dipakai evaluate_model (ROUGE + BERTScore) di atas.
# Bila skrip metrik Hugging Face tidak dapat diunduh, ROUGE-L dihitung dengan paket rouge_score
# (paket yang sama yang dibungkus evaluate.load('rouge')) dan BERTScore dikosongkan.
def evaluasi(preds,refs):
    try:
        return evaluate_model(preds,refs)
    except Exception:
        from rouge_score import rouge_scorer
        sc=rouge_scorer.RougeScorer(['rougeL'])
        return {'rougeL':float(np.mean([sc.score(r,p)['rougeL'].fmeasure for p,r in zip(preds,refs)])),'bertscore_f1':float('nan')}
refs=list(te.answer); HASIL=[]
for k in PRED:
    e=evaluasi(PRED[k],refs)
    HASIL.append({'Model':k,'Loss':INFO[k]['loss'],'ROUGE-L':e['rougeL'],'BERTScore F1':e['bertscore_f1'],
                  'Latensi (ms)':INFO[k]['latensi_ms'],'tok/s':INFO[k]['tok_s']})
HASIL=pd.DataFrame(HASIL); HASIL.to_csv('hasil_evaluasi.csv',index=False)
pd.DataFrame({'question':te.question,'answer':te.answer,**PRED}).to_csv('prediksi_uji.csv',index=False)
display(HASIL.round(4))


# **Evaluasi manual:** nilai 30 sampel (1–5) untuk kebenaran, kelancaran, relevansi. **Analisis kegagalan:** minimal 5 contoh.


# %% sel 30
# Lembar penilaian manual: 30 sampel uji yang sama untuk setiap model (seed 42)
import os
sampel=te.sample(30,random_state=SEED)
lembar=pd.concat([pd.DataFrame({'model':k,'question':sampel.question,'answer':sampel.answer,
                  'prediksi':[PRED[k][list(te.question).index(q)] for q in sampel.question]}) for k in PRED])
for c in ['kebenaran','kelancaran','relevansi']: lembar[c]=''
lembar.to_csv('manual_eval_sheet.csv',index=False)
if os.path.exists('manual_eval.csv'):           # lembar yang sudah dinilai (skala 1-5)
    me=pd.read_csv('manual_eval.csv'); g=me.groupby('model',sort=False)[['kebenaran','kelancaran','relevansi']].mean()
    g['skor manual']=g.mean(axis=1); display(g.round(2))


# %% sel 31
# Analisis kegagalan: jawaban dengan ROUGE-L terendah dari model terbaik
from rouge_score import rouge_scorer
sc=rouge_scorer.RougeScorer(['rougeL'])
terbaik=HASIL.sort_values('ROUGE-L',ascending=False).Model.iloc[0]
g=pd.DataFrame({'question':te.question,'answer':te.answer,'prediksi':PRED[terbaik]})
g['rougeL']=[sc.score(r,p)['rougeL'].fmeasure for p,r in zip(g.prediksi,g.answer)]
print('model terbaik:',terbaik)
display(g.sort_values('rougeL').head(8))
