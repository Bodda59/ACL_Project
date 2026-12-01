"""Review both classifiers on development questions, not the final evaluation set.

Runs no Neo4j queries and calls no generative LLM. First use may download the
existing pretrained embedding model. Results include every mistake and abstention.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

from acl_ms3.config import ROOT, DATA
from acl_ms3.understanding import rules
from acl_ms3.understanding.embeddings import EmbeddingClassifier, MODEL, MIN_SCORE, MIN_MARGIN
from acl_ms3.understanding.entities import extract
from acl_ms3.understanding.gazetteer import Gazetteer
from acl_ms3.understanding.intents import LABELS


def summary(rows, method):
    correct = sum(row[method]['intent'] == row['expected_intent'] for row in rows)
    wrong = sum(row[method]['intent'] is not None and row[method]['intent'] != row['expected_intent'] for row in rows)
    missed = len(rows) - correct - wrong
    return {'cases':len(rows), 'correct':correct, 'wrong_label':wrong,
            'clarify_instead_of_label':missed, 'accuracy':round(correct/len(rows),4),
            'scope':'development only; known overlap; not held-out performance'}


def save_csv(path, rows, method):
    labels = [*LABELS, '<clarify>']
    matrix = {expected:{predicted:0 for predicted in labels} for expected in labels}
    for row in rows:
        matrix[row['expected_intent'] or '<clarify>'][row[method]['intent'] or '<clarify>'] += 1
    with path.open('w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['expected / predicted', *labels])
        writer.writerows([expected,*matrix[expected].values()] for expected in labels)


def calibrate(rows):
    """Development-only search: a wrong accepted label costs three missed labels.

    Gate decisions are fixed; only genuine similarity decisions are calibrated.
    This is a declared tuning objective, not a probability calibration claim.
    """
    candidates=[]
    for minimum in (0.65,0.70,0.75,0.77,0.80,0.82,0.85):
        for margin in (0.0,0.002,0.005,0.01,0.015,0.02,0.03,0.05):
            correct=wrong=missed=0
            for row in rows:
                ranked=row['embedding_ranking_raw']
                if ranked:
                    (best,score),(_,second)=ranked[:2]
                    predicted=best if score >= minimum and score-second >= margin and best!='out_of_scope' else None
                else:
                    predicted=row['embedding']['intent']
                if predicted==row['expected_intent']:correct+=1
                elif predicted is not None:wrong+=1
                else:missed+=1
            candidates.append({'minimum_score':minimum,'minimum_margin':margin,
                               'correct':correct,'wrong_label':wrong,'clarify_instead_of_label':missed,
                               'loss':3*wrong+missed})
    candidates.sort(key=lambda c:(c['loss'],c['wrong_label'],-c['correct'],
                                 abs(c['minimum_score']-MIN_SCORE)+abs(c['minimum_margin']-MIN_MARGIN)))
    return {'purpose':'development threshold selection only; not final evaluation',
            'objective':'minimize 3 * wrong accepted labels + missed labels; ties prefer existing thresholds',
            'selected':candidates[0],'candidates':candidates}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New output directory; existing reports are never overwritten.')
    parser.add_argument('--calibrate',action='store_true',help='Save a development-only threshold grid; does not change configuration.')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('FASTEMBED_CACHE_PATH',str(ROOT/'.cache/fastembed'))
    gaz=Gazetteer.load()
    cases=json.loads((DATA/'classifier_development.json').read_text())['cases']
    model=EmbeddingClassifier()
    rows=[]
    for case in cases:
        extraction=extract(case['question'],gaz)
        rule=rules.classify(extraction)
        neural=model.classify(extraction)
        rows.append({**case,'masked':extraction.masked,
                     'rules':{'intent':rule.intent,**rule.to_dict()},
                     'embedding':{'intent':neural.intent,**neural.to_dict()},
                     'embedding_ranking_raw':model.scores(extraction.masked) if neural.scores else []})
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    report={'purpose':'development review; not final evaluation',
            'timestamp':datetime.now(timezone.utc).isoformat(),
            'model':MODEL,'minimum_score':MIN_SCORE,'minimum_margin':MIN_MARGIN,
            'fingerprints':{name:digest(ROOT/name) for name in (
                'src/acl_ms3/understanding/rules.py','src/acl_ms3/understanding/intents.py',
                'src/acl_ms3/understanding/embeddings.py','data/intent_examples.json','data/classifier_development.json')},
            'summary':{method:summary(rows,method) for method in ('rules','embedding')},'rows':rows}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if args.calibrate:
        calibration=calibrate(rows)
        (args.output/'calibration.json').write_text(json.dumps(calibration,indent=2)+'\n')
        print('Development threshold suggestion:',json.dumps(calibration['selected']))
    for method in ('rules','embedding'):
        save_csv(args.output/f'{method}_confusion.csv',rows,method)
        print(method,json.dumps(report['summary'][method]))
        for row in rows:
            if row[method]['intent'] != row['expected_intent']:
                print(' ',row['id'],row['question'],'expected:',row['expected_intent'],
                      'got:',row[method]['intent'],row[method]['reason'])
    print('Saved development report and confusion matrices to',args.output)


if __name__=='__main__':
    main()
