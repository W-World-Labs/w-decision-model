"""Persistent JSON-lines decision inference over SSH stdio; no tool execution."""
import os
import json
import sys
import time
from pathlib import Path
from mind_decision import DecisionModel

adapter=Path(os.environ.get('DECISION_ADAPTER', '/content/adapter'))
saved_config=json.loads((adapter/'mind_decision_config.json').read_text())
model, tokenizer = DecisionModel.from_pretrained(
    model_name=str(adapter),max_seq_length=saved_config['max_len'],load_in_4bit=saved_config['load_in_4bit'])
DecisionModel.for_inference(model)
print('DECISION_READY', flush=True)
for line in sys.stdin:
    request = json.loads(line)
    started = time.monotonic()
    result = DecisionModel.predict(model, tokenizer, request['state'], request['questions'])
    print('DECISION_RESULT ' + json.dumps({'prediction': result,
          'seconds': time.monotonic()-started}), flush=True)
