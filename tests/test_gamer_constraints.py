import itertools
import unittest


def action(groups):
    return '\n\n<|action_start|>0 0 0 ; '+' ; '.join(' '.join(g) for g in groups)+'<|action_end|>'


class ActionGrammarTests(unittest.TestCase):
    def grammar(self):
        from scripts.training.gamer_constraints import ActionGrammar
        return ActionGrammar()

    def test_every_group_permutation_and_empty_steps_remain_expressible(self):
        from scripts.training.gamer_probe import extract_action,validate_controls
        grammar=self.grammar()
        groups=[()] + [p for n in range(1,5) for p in itertools.permutations('WASD',n)]
        self.assertEqual(len(groups),65)
        for position in range(6):
            for group in groups:
                steps=[()]*6;steps[position]=group;text=action(steps)
                state=grammar.advance(grammar.initial,text)
                with self.subTest(position=position,group=group):
                    self.assertTrue(grammar.complete(state))
                    validate_controls(extract_action('<think></think>'+text),list('WASD'),False)

    def test_all_valid_prefixes_and_bounded_whitespace(self):
        grammar=self.grammar();text=action([('W',),(),('A','D'),(),('S',),()])
        for length in range(len(text)+1):
            state=grammar.advance(grammar.initial,text[:length]);self.assertIsNotNone(state)
            if length<len(text):self.assertFalse(grammar.complete(state))
        self.assertTrue(grammar.complete(grammar.advance(grammar.initial,' '*8+text.strip()+'\n\t')))
        self.assertIsNone(grammar.advance(grammar.initial,' '*9+text.strip()))

    def test_invalid_keys_duplicates_mouse_counts_and_trailing_text_fail_closed(self):
        grammar=self.grammar();valid=action([('W',),(),(),(),(),()])
        bad=[valid.replace(' W',' Up'),valid.replace(' W',' W W'),valid.replace('0 0 0','1 0 0'),
             valid.replace('0 0 0','0.0 0 0'),valid.replace('<|action_end|>',' ;<|action_end|>'),
             valid+'oops',valid.replace(' W',' WASD'),valid.replace(' W',' w')]
        for text in bad:
            with self.subTest(text=text):self.assertIsNone(grammar.advance(grammar.initial,text))
        self.assertFalse(grammar.complete(grammar.advance(grammar.initial,valid[:-1])))

    def test_decoder_scope_cannot_silently_apply_to_other_tasks_or_reasoning(self):
        from scripts.training.gamer_constraints import validate_decoder_condition
        case={'allowed_keys':list('WASD'),'mouse_allowed':False};condition={'decoder':'wasd-zero-v1','reasoning':False}
        validate_decoder_condition(condition,case)
        for bad in [dict(case,mouse_allowed=True),dict(case,allowed_keys=['W'])]:
            with self.assertRaises(ValueError):validate_decoder_condition(condition,bad)
        with self.assertRaises(ValueError):validate_decoder_condition(dict(condition,reasoning=True),case)
        with self.assertRaises(ValueError):validate_decoder_condition(dict(condition,decoder='unknown'),case)


class ToyTokenizer:
    def __init__(self):
        chars=sorted(set('\n\t\r 0;WASD<|action_start|><|action_end|>'))
        self.pieces=chars+['\n\n','<|action_start|>','0 0 0',' W',' A',' S',' D',' ;','<|action_end|>',' Up','1','<eos>']
        self.eos_token_id=len(self.pieces)-1;self.all_special_ids=[self.eos_token_id]
    def get_vocab(self):return {value:index for index,value in enumerate(self.pieces)}
    def decode(self,ids,**kwargs):return ''.join(self.pieces[i] for i in ids)


class TokenGrammarTests(unittest.TestCase):
    def test_legal_budget_truncation_is_retained(self):
        from scripts.training.gamer_constraints import TokenGrammar,WASDLogitsProcessor
        tokenizer=ToyTokenizer();vocab=TokenGrammar.from_tokenizer(tokenizer)
        text='<|action_start|>0 0 0 ; W'
        ids=[tokenizer.pieces.index(c) for c in text]
        with self.assertRaises(ValueError):vocab.validate_ids(ids)
        result=vocab.validate_ids(ids,require_complete=False)
        self.assertFalse(result['complete'])
        self.assertEqual(result['validated_tokens'],len(ids))
        self.assertFalse(WASDLogitsProcessor(vocab,1).finish([])['complete'])

    def test_eos_is_never_serialized_as_an_action_token(self):
        from scripts.training.gamer_constraints import TokenGrammar
        tokenizer=ToyTokenizer();vocab=TokenGrammar.from_tokenizer(tokenizer)
        done=vocab.grammar.advance(vocab.grammar.initial,action([()]*6))
        self.assertNotIn(tokenizer.eos_token_id,vocab.allowed_ids(done))

    def test_multichar_tokens_are_checked_at_every_boundary(self):
        from scripts.training.gamer_constraints import TokenGrammar
        tokenizer=ToyTokenizer();vocab=TokenGrammar.from_tokenizer(tokenizer)
        state=vocab.grammar.advance(vocab.grammar.initial,'\n\n<|action_start|>0 0 0 ;')
        allowed=vocab.allowed_ids(state)
        self.assertIn(tokenizer.pieces.index(' W'),allowed)
        self.assertIn(tokenizer.pieces.index(' ;'),allowed)
        self.assertNotIn(tokenizer.pieces.index(' Up'),allowed)
        self.assertNotIn(tokenizer.eos_token_id,allowed)
        self.assertEqual(vocab.fingerprint,TokenGrammar.from_tokenizer(tokenizer).fingerprint)
        text=action([('W',),(),('S',),(),(),()]);ids=[tokenizer.pieces.index(c) for c in text]
        self.assertTrue(vocab.validate_ids(ids)['complete'])
        with self.assertRaises(ValueError):vocab.validate_ids(ids[:-1])
        with self.assertRaises(ValueError):vocab.validate_ids(ids+[tokenizer.pieces.index('1')])

    def test_real_tensor_mask_preserves_legal_logits_and_rejects_bad_prefix_or_nan(self):
        try:import torch
        except ImportError:self.skipTest('optional torch CPU dependency unavailable')
        from scripts.training.gamer_constraints import TokenGrammar,WASDLogitsProcessor
        tokenizer=ToyTokenizer();vocab=TokenGrammar.from_tokenizer(tokenizer)
        processor=WASDLogitsProcessor(vocab,2)
        scores=torch.zeros((1,len(tokenizer.pieces)));scores[0,tokenizer.pieces.index(' Up')]=100
        masked=processor(torch.tensor([[1,2]]),scores)
        allowed=vocab.allowed_ids(vocab.grammar.initial)
        self.assertTrue(torch.equal(masked[0,allowed],scores[0,allowed]))
        self.assertTrue(torch.isneginf(masked[0,tokenizer.pieces.index(' Up')]))
        self.assertGreater(processor.trace[0]['allowed_probability_mass'],0)
        self.assertLess(processor.trace[0]['allowed_probability_mass'],1)
        with self.assertRaises(ValueError):processor(torch.tensor([[1,2,tokenizer.pieces.index(' Up')]]),scores)
        bad=scores.clone();bad[0,allowed[0]]=float('nan')
        with self.assertRaises(ValueError):WASDLogitsProcessor(vocab,2)(torch.tensor([[1,2]]),bad)


if __name__=='__main__':unittest.main()
