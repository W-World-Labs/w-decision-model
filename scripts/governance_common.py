"""Shared, gold-free prompts and lazy source records for governance experiments."""
from array import array
import json
import math
import os
from pathlib import Path

BASE = 'unsloth/Qwen3.5-0.8B'
REVISION = '23c69c53358a07516b5827588b3fdb12ae78fd65'
MAX_LENGTH = 16384
SCHEMAS = {
    'cell_error': '{"decision":"keep or repair","value":"canonical cell value"}',
    'pii': '{"decision":"present or absent","spans":[{"text":"exact source substring","occurrence":0,"label":"PII type"}]}',
    'relation_extraction': '{"decision":"related or none","relations":["Wikidata relation ID"]}',
}
PII_TYPES = 'account_pin,api_key,bank_routing_number,bban,company,credit_card_number,credit_card_security_code,customer_id,date,date_of_birth,date_time,driver_license_number,email,employee_id,first_name,iban,ipv4,ipv6,last_name,local_latlng,name,passport_number,password,phone_number,ssn,street_address,swift_bic_code,time,user_name'


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def decision_prediction(option_ids, logits, temperature):
    """Persist the full served distribution, with its exact option order and temperature."""
    keys, values, temperature = list(option_ids), [float(v) for v in logits], float(temperature)
    if (not keys or len(keys) != len(set(keys)) or len(keys) != len(values) or
        not all(math.isfinite(v) for v in values) or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('Invalid decision logits, option IDs or served temperature')
    maximum = max(values)
    weights = [math.exp((v-maximum)/temperature) for v in values]
    total = sum(weights)
    return dict(decision=keys[values.index(maximum)], option_ids=keys, logits=values,
                probabilities={k: v/total for k, v in zip(keys, weights)}, temperature=temperature)



def occurrences(text, value):
    positions = []
    if not value:return positions
    start = 0
    while True:
        start = text.find(value, start)
        if start < 0:return positions
        positions.append(start)
        start += 1


def generation_output(row):
    if row['task'] != 'pii':return row['output']
    text = row['state']['text']
    spans = []
    for span in row['output']['spans']:
        value = text[span['start']:span['end']]
        positions = occurrences(text, value)
        spans.append({'text': value, 'occurrence': positions.index(span['start']), 'label': span['label']})
    return {'decision': row['output']['decision'], 'spans': spans}


def messages(row, demonstrations=(), decision_only=False, explicit_choices=True):
    schema = '{"decision":"one of the provided choice keys"}' if decision_only else SCHEMAS.get(row['task'], '{"decision":"one of the provided choice keys"}')
    system = 'Perform the data governance task. Return only a valid JSON object, without reasoning or markdown. Output schema: ' + schema
    if decision_only and explicit_choices:
        system += ' The decision value must be exactly one of these JSON strings: ' + compact(list(row['questions']['decision']['criteria'])) + '. Copy the selected string exactly; do not output a type name, relation ID, or explanation unless it is itself one of these strings.'
    if row['task'] == 'pii' and not decision_only:
        system += ' Copy exact source text for each span. occurrence is the zero-based index among all exact matches of that substring, including overlapping matches. Allowed PII labels: ' + PII_TYPES
    result = [{'role': 'system', 'content': system}]
    for d in demonstrations:
        assert d['task'] == row['task']
        demo_state = {k:v for k,v in d['state'].items() if k != 'allowed_relations'} if d['task']=='relation_extraction' else d['state']
        result += [{'role': 'user', 'content': compact({'state': demo_state, 'questions': d['questions']})},
                   {'role': 'assistant', 'content': compact({'decision': d['output']['decision']} if decision_only else generation_output(d))}]
    result.append({'role': 'user', 'content': compact({k: row[k] for k in ('state', 'questions')})})
    return result


def prompt(row, tokenizer, demonstrations=(), decision_only=False, explicit_choices=True):
    return tokenizer.apply_chat_template(messages(row, demonstrations, decision_only, explicit_choices), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


class Records:
    """Store byte offsets, not millions of Python dictionaries or token lists."""
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = array('Q')
        index = self.path.with_suffix('.offsets')
        if index.exists() and index.stat().st_mtime >= self.path.stat().st_mtime:
            with index.open('rb') as f:
                self.offsets.fromfile(f, index.stat().st_size // 8)
        else:
            with self.path.open('rb') as f:
                while True:
                    pos = f.tell()
                    if not f.readline():
                        break
                    self.offsets.append(pos)
            with index.open('wb') as f:
                self.offsets.tofile(f)
        self.handle = None
        self.pid = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        if self.handle is None or self.pid != os.getpid():
            self.handle = self.path.open('rb')
            self.pid = os.getpid()
        self.handle.seek(self.offsets[i])
        return json.loads(self.handle.readline())


def decode_json(text, row, decision_only=False):
    """Malformed or out-of-schema output stays a scored failure, never a guessed label."""
    try:
        obj = json.loads(text)
        if not isinstance(obj, dict) or obj.get('decision') not in row['questions']['decision']['criteria']:
            return None
        if decision_only:
            return obj
        if row['task'] == 'cell_error' and not isinstance(obj.get('value'), str):
            return None
        if row['task'] == 'relation_extraction':
            if not isinstance(obj.get('relations'), list) or not all(isinstance(x, str) for x in obj['relations']):
                return None
        if row['task'] == 'pii':
            if not isinstance(obj.get('spans'), list):
                return None
            normalized = []
            for span in obj['spans']:
                if not isinstance(span, dict) or not isinstance(span.get('text'), str) or type(span.get('occurrence')) is not int:
                    return None
                matches = occurrences(row['state']['text'], span['text'])
                index = span['occurrence']
                if not 0 <= index < len(matches) or span.get('label') not in PII_TYPES.split(','):
                    return None
                start = matches[index]
                normalized.append({'start': start, 'end': start+len(span['text']), 'label': span['label']})
            obj['spans'] = normalized
        return obj
    except (ValueError, TypeError):
        return None
