"""Fresh-process vision and text reload check for the selected student."""
import json
from PIL import Image
from train_multitask import ROOT,DATA,load
from mind_decision import DecisionModel
model,processor=load(ROOT/'adapter')
probe=json.loads((ROOT/'reload-probe.json').read_text());row=probe['row']
calls=[0]
visual=next(m for n,m in model.named_modules() if n.endswith('.visual'))
hook=visual.register_forward_hook(lambda *args:calls.__setitem__(0,calls[0]+1))
actual=DecisionModel.predict(model,processor,row['state'],row['questions'],images=[Image.open(DATA/row['image']).convert('RGB')])['move']
expected=probe['prediction'];delta=max(abs(actual['probabilities'][k]-v) for k,v in expected['probabilities'].items())
assert delta<.01 and actual['answer']==expected['answer'] and calls[0]>0
hook.remove()
text=probe['text_row'];questions=text['questions']
if isinstance(questions,str):questions=json.loads(questions)
pred=DecisionModel.predict(model,processor,text['state'],questions)
text_delta=max(abs(pred[k]['probabilities'][option]-value) for k,v in probe['text_prediction'].items() for option,value in v['probabilities'].items())
assert text_delta<.01 and all(pred[k]['answer']==v['answer'] for k,v in probe['text_prediction'].items())
(ROOT/'reload-check.json').write_text(json.dumps({'passed':True,'vision_calls':calls[0],'vision_probability_delta':delta,'text_probability_delta':text_delta},indent=2))
print('RELOAD_OK',delta,text_delta,flush=True)
