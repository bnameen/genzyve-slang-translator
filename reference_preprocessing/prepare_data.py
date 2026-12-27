"""Reproducible preprocessing and separate T5/BART tokenization; no training."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import re
import unicodedata
import emoji
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

COLUMNS = ['slang', 'input_text', 'target_text']
MODEL_IDS = {'t5_small': 'google-t5/t5-small', 'bart_base': 'facebook/bart-base'}
T5_PREFIX = 'rewrite slang into standard English: '

def normalize_text(text):
    # NFC preserves compatibility characters; do not lowercase stored text.
    text = unicodedata.normalize('NFC', text)
    text = emoji.replace_emoji(text, replace=lambda symbol, data: ' emoji ' + emoji.demojize(symbol, language='en').strip(':').replace('_', ' ') + ' ')
    return re.sub(r'\s+', ' ', text).strip()

def comparison_key(text):
    # This aggressive normalization is for grouping only, never model inputs.
    text = unicodedata.normalize('NFKC', text).casefold()
    text = text.replace('’', "'").replace('‘', "'")
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', text)).strip()

def load_and_preprocess(csv_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f'Expected {COLUMNS}; found {reader.fieldnames}')
        raw = list(reader)
    rows, changes = [], []
    seen_pairs, duplicates = set(), []
    for line, row in enumerate(raw, 2):
        if None in row or any(row.get(k) is None for k in COLUMNS):
            raise ValueError(f'Malformed CSV record starting near row {line}')
        clean = {k: normalize_text(row[k]) for k in COLUMNS}
        if any(not clean[k] for k in COLUMNS):
            raise ValueError(f'Empty field at record {line}; review before continuing')
        for field in COLUMNS:
            if clean[field] != row[field]:
                changes.append({'csv_row':line, 'field':field,
                                'before':row[field], 'after':clean[field]})
        pair = (clean['input_text'], clean['target_text'])
        if pair in seen_pairs:
            duplicates.append({'csv_row':line, **clean})
            continue
        seen_pairs.add(pair)
        rows.append({'row_id':f'row_{line-1:05d}', **clean})
    with (output_dir/'preprocessed.csv').open('w', encoding='utf-8-sig', newline='') as h:
        writer=csv.DictWriter(h, fieldnames=['row_id']+COLUMNS)
        writer.writeheader(); writer.writerows(rows)
    (output_dir/'normalization_changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2))
    (output_dir/'duplicate_pairs_removed.json').write_text(json.dumps(duplicates,ensure_ascii=False,indent=2))
    report = {'input_sha256': hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
              'input_rows':len(raw), 'retained_rows':len(rows),
              'exact_pairs_removed':len(duplicates), 'normalized_cells':len(changes),
              'empty_fields':0, 'emoji_handling':'Replace emojis with literal English names for both models; preserve originals in normalization_changes.json.'}
    return rows, report

def make_groups(rows):
    # Union rows sharing a normalized input or an exact masked sentence template.
    # The slang field contains both expressions and descriptive tags. Mask only
    # entries that actually occur in that row's input, with word boundaries.
    # This is a conservative heuristic, not semantic clustering or a guarantee
    # against all possible near-duplicate/template leakage.
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b: parent[max(a,b)]=min(a,b)
    input_owners, template_owners = {}, {}
    for i,row in enumerate(rows):
        key = comparison_key(row['input_text'])
        if key in input_owners: union(i,input_owners[key])
        else: input_owners[key]=i
        template=row['input_text']
        replacements=0
        terms=sorted(set(t.strip() for t in row['slang'].split(',') if t.strip()),key=lambda t:(-len(t),t))
        for term in terms:
            template,n = re.subn(r'(?<!\w)'+re.escape(term)+r'(?!\w)',
                                 ' SLANGTOKEN ',template,flags=re.I)
            replacements+=n
        template=comparison_key(template)
        other_words=[w for w in template.split() if w!='slangtoken']
        if replacements and len(other_words)>=2:
            if template in template_owners: union(i,template_owners[template])
            else: template_owners[template]=i
    return np.array([f'group_{find(i):05d}' for i in range(len(rows))])

def split_data(rows, report, output_dir, seed=42):
    output_dir=Path(output_dir); groups=make_groups(rows)
    idx=np.arange(len(rows))
    # GroupShuffleSplit fractions refer to groups; row counts are approximate.
    trainval_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=0.10,random_state=seed).split(idx,groups=groups))
    tr_local,va_local=next(GroupShuffleSplit(n_splits=1,test_size=1/9,random_state=seed).split(trainval_idx,groups=groups[trainval_idx]))
    indices={'train':trainval_idx[tr_local], 'validation':trainval_idx[va_local], 'test':test_idx}
    splits={k:[rows[int(i)] for i in sorted(v)] for k,v in indices.items()}
    for name,data in splits.items():
        with (output_dir/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=['row_id']+COLUMNS)
            writer.writeheader();writer.writerows(data)
    memberships=[]
    for name,values in indices.items():
        for i in values:
            memberships.append({'row_id':rows[int(i)]['row_id'],'split':name,'group_id':str(groups[i])})
    with (output_dir/'split_membership.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=['row_id','split','group_id']);w.writeheader();w.writerows(memberships)
    names=list(indices)
    checks={}
    for a_i,a in enumerate(names):
        for b in names[a_i+1:]:
            a_groups=set(groups[indices[a]]); b_groups=set(groups[indices[b]])
            a_inputs={comparison_key(r['input_text']) for r in splits[a]}
            b_inputs={comparison_key(r['input_text']) for r in splits[b]}
            assert not a_groups & b_groups
            assert not a_inputs & b_inputs
            checks[f'{a}_vs_{b}']={'shared_groups':0,'shared_normalized_inputs':0}
    assert sum(map(len,splits.values()))==len(rows)
    assert len({r['row_id'] for data in splits.values() for r in data})==len(rows)
    input_targets={}
    for r in rows:input_targets.setdefault(comparison_key(r['input_text']),set()).add(r['target_text'])
    multi={k:v for k,v in input_targets.items() if len(v)>1}
    with (output_dir/'multiple_targets.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=['row_id']+COLUMNS);w.writeheader()
        w.writerows(r for r in rows if comparison_key(r['input_text']) in multi)
    report.update({'seed':seed,'groups':len(set(groups)),
                   'largest_group_rows':int(max(Counter(groups).values())),
                   'splits':{k:{'rows':len(v),'percent':round(100*len(v)/len(rows),2)} for k,v in splits.items()},
                   'multiple_target_inputs':len(multi),'leakage_checks':checks,
                   'grouping_limit':'Exact normalized inputs and exact masked templates only; residual near duplicates require review.'})
    (output_dir/'preprocessing_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return splits,report

def tokenize_models(splits, output_dir, max_input_length=128, max_target_length=128):
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq
    output_dir=Path(output_dir)
    summary={}
    for short_name,checkpoint in MODEL_IDS.items():
        tokenizer=AutoTokenizer.from_pretrained(checkpoint,use_fast=True)
        model_dir=output_dir/short_name;model_dir.mkdir(parents=True,exist_ok=True)
        tokenizer.save_pretrained(model_dir/'tokenizer')
        prefix=T5_PREFIX if short_name=='t5_small' else ''
        stats={};examples=[]
        for name,rows in splits.items():
            source=[prefix+r['input_text'] for r in rows]
            # Deliberately measure full lengths BEFORE allowing truncation.
            encoded=tokenizer(source,padding=False,truncation=False)
            target=tokenizer(text_target=[r['target_text'] for r in rows],padding=False,truncation=False)
            input_lengths=[len(x) for x in encoded['input_ids']]
            target_lengths=[len(x) for x in target['input_ids']]
            over_in=sum(n>max_input_length for n in input_lengths)
            over_out=sum(n>max_target_length for n in target_lengths)
            if over_in or over_out:
                raise ValueError(f'{checkpoint} {name}: {over_in} inputs/{over_out} targets exceed limits. Increase limits; no rows were silently truncated.')
            with (model_dir/f'{name}.jsonl').open('w',encoding='utf-8') as h:
                for row,ids,mask,labels in zip(rows,encoded['input_ids'],encoded['attention_mask'],target['input_ids']):
                    h.write(json.dumps({'row_id':row['row_id'],'input_ids':ids,'attention_mask':mask,'labels':labels})+'\n')
            unknown_inputs=sum(tokenizer.unk_token_id in ids for ids in encoded['input_ids'])
            unknown_targets=sum(tokenizer.unk_token_id in ids for ids in target['input_ids'])
            stats[name]={'unknown_input_rows':unknown_inputs,'unknown_target_rows':unknown_targets,'rows':len(rows),'input_max_tokens':max(input_lengths),
                         'target_max_tokens':max(target_lengths),'input_p95_tokens':float(np.percentile(input_lengths,95)),
                         'target_p95_tokens':float(np.percentile(target_lengths,95)),
                         'truncated_inputs':0,'truncated_targets':0}
            if name=='train':
                # Longest and shortest targets demonstrate real padding.
                picks=[int(np.argmin(target_lengths)),int(np.argmax(target_lengths))]
                for j in picks:
                    examples.append({'input_ids':encoded['input_ids'][j],
                                     'attention_mask':encoded['attention_mask'][j],
                                     'labels':target['input_ids'][j]})
                first=rows[0]
                example={'row_id':first['row_id'],'checkpoint':checkpoint,'input_text':first['input_text'],
                         'model_input':source[0],'target_text':first['target_text'],
                         'input_tokens':tokenizer.convert_ids_to_tokens(encoded['input_ids'][0]),
                         'input_ids':encoded['input_ids'][0],'attention_mask':encoded['attention_mask'][0],
                         'labels':target['input_ids'][0],
                         'decoded_input':tokenizer.decode(encoded['input_ids'][0],skip_special_tokens=True),
                         'decoded_target':tokenizer.decode(target['input_ids'][0],skip_special_tokens=True)}
                (model_dir/'tokenization_example.json').write_text(json.dumps(example,ensure_ascii=False,indent=2))
        # Padding happens by batch, with -100 label padding ignored by loss.
        # NumPy works here without loading model weights or PyTorch.
        collator=DataCollatorForSeq2Seq(tokenizer=tokenizer,model=None,padding=True,
                                       label_pad_token_id=-100,return_tensors='np')
        batch=collator(examples)
        assert np.any(batch['labels']==-100)
        (model_dir/'padding_example.json').write_text(json.dumps({k:v.tolist() for k,v in batch.items()},indent=2))
        stats.update({'checkpoint':checkpoint,'prefix':prefix,'input_limit':max_input_length,
                      'target_limit':max_target_length,'dynamic_padding':True,
                      'label_padding_id':-100,
                      'tokenizer_revision':tokenizer.init_kwargs.get('_commit_hash'),
                      'padding_example_shapes':{k:list(v.shape) for k,v in batch.items()}})
        summary[short_name]=stats
    summary['versions']={p:importlib.metadata.version(p) for p in ['transformers','tokenizers','sentencepiece','numpy','scikit-learn','emoji']}
    (output_dir/'tokenization_report.json').write_text(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path',type=Path)
    parser.add_argument('--output',type=Path,default=Path('prepared'))
    parser.add_argument('--skip-tokenization',action='store_true')
    args=parser.parse_args()
    rows,report=load_and_preprocess(args.csv_path,args.output)
    splits,report=split_data(rows,report,args.output)
    print(json.dumps(report,indent=2))
    if not args.skip_tokenization:
        print(json.dumps(tokenize_models(splits,args.output),indent=2))
