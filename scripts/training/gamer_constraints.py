"""Finite six-step WASD/zero-mouse decoding, an explicit restricted-engine condition.

No target actions, templates for whole actions, model, network or input execution.
Whitespace is bounded; all within-group permutations and all six-step combinations
remain possible. The caller supplies a closed empty-think prefill and batch one.
"""
from functools import lru_cache
import hashlib
import json
import math
import time

from scripts.training.data import require

START='<|action_start|>'
END='<|action_end|>'
WHITE=' \n\t\r'
ALPHABET=frozenset(START+END+'0WASD;'+WHITE)


def validate_decoder_condition(condition,case):
    mode=condition.get('decoder','none')
    require(mode in ('none','wasd-zero-v1'),'unknown decoder mode')
    if mode!='none':
        require(condition['reasoning'] is False,'constraint requires closed empty-think prefill')
        require(set(case['allowed_keys'])==set('WASD') and len(case['allowed_keys'])==4
                and case['mouse_allowed'] is False,'constraint supports only WASD/zero-mouse tasks')


class ActionGrammar:
    def __init__(self,max_whitespace=8):
        require(type(max_whitespace) is int and 1<=max_whitespace<=32,'bounded whitespace required')
        self.max_whitespace=max_whitespace
        self.parts=(('ws',0),('lit',START),('ws',0),('lit','0'),('ws',1),('lit','0'),
                    ('ws',1),('lit','0'),('ws',0),('lit',';'))
        self.initial=('prefix',0,0)

    @lru_cache(maxsize=65536)
    def _step(self,state,char):
        if state is None:return None
        phase=state[0]
        if phase=='prefix':
            _,index,position=state
            while index<len(self.parts):
                kind,value=self.parts[index]
                if kind=='ws':
                    if char in WHITE:
                        return ('prefix',index,position+1) if position<self.max_whitespace else None
                    if position<value:return None
                    index+=1;position=0;continue
                if char!=value[position]:return None
                position+=1
                if position==len(value):index+=1;position=0
                return ('prefix',index,position)
            return self._step(('group',0,0,0),char)
        if phase=='group':
            _,group,used,spaces=state
            if char in WHITE:
                return ('group',group,used,spaces+1) if spaces<self.max_whitespace else None
            if char in 'WASD':
                bit=1<<'WASD'.index(char)
                if used&bit or (used and not spaces):return None
                return ('group',group,used|bit,0)
            if char==';' and group<5:return ('group',group+1,0,0)
            if char=='<' and group==5:return ('end',1)
            return None
        if phase=='end':
            offset=state[1]
            if char!=END[offset]:return None
            return ('done',0) if offset+1==len(END) else ('end',offset+1)
        if phase=='done':
            return ('done',state[1]+1) if char in WHITE and state[1]<self.max_whitespace else None
        raise ValueError('unknown grammar state')

    def advance(self,state,text):
        for char in text:
            state=self._step(state,char)
            if state is None:break
        return state

    @staticmethod
    def complete(state):return state is not None and state[0]=='done'


class TokenGrammar:
    def __init__(self,pieces,eos_token_id,excluded_ids=()):
        self.grammar=ActionGrammar()
        self.eos_token_id=eos_token_id
        self.excluded_ids=sorted(set(excluded_ids)|{eos_token_id})
        self.pieces={i:s for i,s in pieces.items() if i not in self.excluded_ids
                     and s and set(s)<=ALPHABET}
        require(self.pieces,'no usable ASCII grammar tokens')
        payload={'pieces':sorted(self.pieces.items()),'eos_token_id':eos_token_id,
                 'excluded_ids':self.excluded_ids,'max_whitespace':self.grammar.max_whitespace,
                 'mode':'wasd-zero-v1','eos_policy':'never serialize; stop at action_end'}
        self.fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        self.decode=None
        self.allowed_ids(self.grammar.initial)

    @classmethod
    def from_tokenizer(cls,tokenizer,*,eos_token_id=None,excluded_ids=None):
        eos=tokenizer.eos_token_id if eos_token_id is None else eos_token_id
        require(type(eos) is int and eos>=0,'one explicit EOS token required')
        excluded=getattr(tokenizer,'all_special_ids',[]) if excluded_ids is None else excluded_ids
        pieces={}
        for index in sorted(set(tokenizer.get_vocab().values())):
            try:piece=tokenizer.decode([index],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            except TypeError:piece=tokenizer.decode([index],skip_special_tokens=False)
            if piece and set(piece)<=ALPHABET:pieces[index]=piece
        result=cls(pieces,eos,excluded)
        def decode(ids):
            try:return tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            except TypeError:return tokenizer.decode(ids,skip_special_tokens=False)
        result.decode=decode
        return result

    @lru_cache(maxsize=4096)
    def allowed_ids(self,state):
        require(state is not None,'invalid generated prefix')
        ids=[i for i,s in self.pieces.items() if self.grammar.advance(state,s) is not None]
        require(ids,'no legal continuation; never fall back to an unconstrained distribution')
        return sorted(ids)

    def validate_ids(self,ids,trace=None,*,require_complete=True):
        state=self.grammar.initial
        if trace is not None:require(len(trace)==len(ids),'constraint trace/token count mismatch')
        for offset,index in enumerate(ids):
            allowed=self.allowed_ids(state)
            require(index in allowed,'generated token was forbidden by grammar')
            if trace is not None:
                row=trace[offset]
                require(row['allowed_count']==len(allowed) and row['allowed_ids_sha256']==
                        hashlib.sha256(json.dumps(allowed).encode()).hexdigest(),'constraint candidate identity mismatch')
                mass=math.exp(row['allowed_logsumexp']-row['full_logsumexp'])
                require(math.isfinite(mass) and 0<=mass<=1+1e-5 and
                        abs(mass-row['allowed_probability_mass'])<1e-6,'invalid pre-sampling probability mass')
                require(row['raw_top_allowed']==(row['raw_top_id'] in allowed),'raw top-token permission mismatch')
                require(math.isfinite(row['processor_ms']) and row['processor_ms']>=0,'invalid processor timing')
            state=self.grammar.advance(state,self.pieces[index])
        complete=self.grammar.complete(state)
        require(not require_complete or complete,'constrained action was incomplete')
        self.check_decoding(ids,''.join(self.pieces.get(i,'') for i in ids))
        return {'complete':complete,'validated_tokens':len(ids)}

    def check_decoding(self,ids,text):
        require(self.decode is None or self.decode(ids)==text,'tokenizer decoding is not additive ASCII')


class WASDLogitsProcessor:
    def __init__(self,vocabulary,prompt_length):
        self.vocabulary=vocabulary;self.prompt_length=prompt_length
        self.state=vocabulary.grammar.initial;self.ids=[];self.observed_ids=[];self.text='';self.trace=[]
        self.indices={}

    def __call__(self,input_ids,scores):
        import torch
        begin=time.perf_counter_ns()
        require(input_ids.ndim==scores.ndim==2 and input_ids.shape[0]==scores.shape[0]==1,
                'constraint requires single-sequence generation without beams')
        ids=input_ids[0,self.prompt_length:].tolist()
        self.observed_ids=ids
        require(ids[:len(self.ids)]==self.ids and len(ids)==len(self.ids)+bool(self.trace),
                'nonmonotonic generation or unexpected processor invocation')
        for index in ids[len(self.ids):]:
            require(index in self.vocabulary.pieces,'generated token is outside ASCII grammar vocabulary')
            self.text+=self.vocabulary.pieces[index]
            self.state=self.vocabulary.grammar.advance(self.state,self.vocabulary.pieces[index])
        require(self.state is not None,'illegal generated token prefix')
        self.ids=ids
        self.vocabulary.check_decoding(ids,self.text)
        allowed=self.vocabulary.allowed_ids(self.state)
        require(max(allowed)<scores.shape[-1],'tokenizer/model vocabulary mismatch')
        key=(self.state,str(scores.device))
        if key not in self.indices:self.indices[key]=torch.tensor(allowed,device=scores.device)
        indices=self.indices[key];selected=scores[0,indices].float()
        full_norm=float(torch.logsumexp(scores[0].float(),dim=-1))
        allowed_norm=float(torch.logsumexp(selected,dim=-1))
        require(math.isfinite(full_norm) and math.isfinite(allowed_norm),'non-finite candidate distribution')
        raw_top=int(scores[0].argmax())
        result=torch.full_like(scores,float('-inf'));result[0,indices]=scores[0,indices]
        if scores.is_cuda:torch.cuda.synchronize(scores.device)
        self.trace.append({'allowed_count':len(allowed),'allowed_ids_sha256':hashlib.sha256(json.dumps(allowed).encode()).hexdigest(),
                 'full_logsumexp':full_norm,'allowed_logsumexp':allowed_norm,
                 'allowed_probability_mass':math.exp(allowed_norm-full_norm),
                 'raw_top_id':raw_top,'raw_top_allowed':raw_top in allowed,
                 'processor_ms':(time.perf_counter_ns()-begin)/1e6})
        return result

    def finish(self,ids):
        result=self.vocabulary.validate_ids(ids,self.trace,require_complete=False)
        result.update(mode='wasd-zero-v1',trace=self.trace,
                      processor_ms=sum(r['processor_ms'] for r in self.trace))
        return result
