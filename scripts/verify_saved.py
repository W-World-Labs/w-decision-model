"""Verify a fresh process can reload the saved decision head and adapter."""
import os
import json
from pathlib import Path
from mind_decision import DecisionModel

out = Path(os.environ.get('DECISION_OUTPUT', '/content/decision-run'))
expected = json.loads((out/'prediction.json').read_text())
saved_config = json.loads((out/'adapter/mind_decision_config.json').read_text())
model, tokenizer = DecisionModel.from_pretrained(
    model_name=str(out/'adapter'), max_seq_length=saved_config['max_len'], load_in_4bit=saved_config['load_in_4bit'])
DecisionModel.for_inference(model)
probe = json.loads((out/'probe.json').read_text()) if (out/'probe.json').exists() else {
    'state':'I was charged twice. Please refund the duplicate payment.',
    'questions':{'refund':{'type':'noul','instructions':'Does the customer request a refund?'}}}
actual = DecisionModel.predict(model, tokenizer, probe['state'], probe['questions'])
actual = json.loads(json.dumps(actual))
error = 0.0
for key in probe['questions']:
    assert actual[key]['answer'] == expected[key]['answer'], 'Reload changed answer'
    a, b = actual[key]['probabilities'], expected[key]['probabilities']
    assert a.keys() == b.keys(), 'Reload changed option keys'
    error = max(error, max(abs(a[k]-b[k]) for k in a))
assert error < 0.01, f'Reload changed probabilities: {error}'
(out/'reload-check.json').write_text(json.dumps({'passed':True, 'max_probability_delta':error}, indent=2))
print('RELOAD_OK', error, flush=True)
