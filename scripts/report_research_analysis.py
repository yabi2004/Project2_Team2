"""Post-hoc descriptive analyses of frozen final results; no model fitting."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/final'

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))

def wilson(successes, trials):
    """Two-sided 95% Wilson score interval, conditional binomial model."""
    assert 0 <= successes <= trials and trials > 0
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z*z/trials
    center = (p + z*z/(2*trials))/denominator
    half = z*math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials))/denominator
    return [max(0., center-half), min(1., center+half)]

def standardized_f1(recall, fpr, prevalence):
    return 2*prevalence*recall/(prevalence*(1+recall)+(1-prevalence)*fpr)

def analyze():
    inputs = [BASE/'unsw/test/comparison.csv', BASE/'cic/binary_comparison.csv',
              BASE/'phishing/binary_comparison.csv', BASE/'phishing/split_counts.csv',
              BASE/'transfer/comparison.csv', BASE/'unsw/multiclass/test/per_class_test.csv',
              BASE/'unsw/binary_errors_by_category.csv', BASE/'cic/per_class_metrics.csv']
    def counts(label, row, negatives, positives):
        fp=round(float(row['false_positive_rate'])*negatives)
        tp=round(float(row['recall'])*positives)
        tn=negatives-fp;fn=positives-tp
        assert abs(fp/negatives-float(row['false_positive_rate'])) < 1e-10
        assert abs(tp/positives-float(row['recall'])) < 1e-10
        assert abs(2*tp/(2*tp+fp+fn)-float(row['f1'])) < 1e-10
        return dict(label=label, model=row['model'], tn=tn,fp=fp,fn=fn,tp=tp,
                    fpr=fp/negatives,recall=tp/positives,
                    fpr_ci=wilson(fp,negatives),recall_ci=wilson(tp,positives))
    unsw=max(read_csv(inputs[0]),key=lambda r:float(r['cv_f1_mean']))
    cic=max(read_csv(inputs[1]),key=lambda r:float(r['cv_mean']))
    phi=max(read_csv(inputs[2]),key=lambda r:float(r['cv_mean']))
    splits=read_csv(inputs[3])
    neg=int(next(r['held_out_test_20pct'] for r in splits if r['label']=='Legitimate'))
    pos=int(next(r['held_out_test_20pct'] for r in splits if r['label']=='Phishing'))
    transfer=read_csv(inputs[4]);primary=[r for r in transfer if r['variant']=='packet_duration_primary']
    source=next(r for r in primary if r['dataset'].startswith('UNSW'))
    target=next(r for r in primary if r['dataset'].startswith('CIC'))
    rows=[counts('UNSW full',unsw,37000,45332),counts('CIC within',cic,83134,16866),
          counts('PhiUSIIL',phi,neg,pos),counts('Transfer source',source,37000,45332),
          counts('Transfer target',target,83134,16866)]
    prevalence=16866/100000
    source_reweighted=standardized_f1(float(source['recall']),float(source['false_positive_rate']),prevalence)
    assert abs(standardized_f1(float(target['recall']),float(target['false_positive_rate']),prevalence)-float(target['f1']))<1e-10
    mc=[r for r in read_csv(inputs[5]) if r['strategy']=='class_weight']
    binary={r['category']:r for r in read_csv(inputs[6])}
    rare=[]
    for row in mc:
        if row['attack_cat']=='Normal':continue
        n=int(row['support']);correct=round(float(row['recall'])*n)
        rare.append(dict(category=row['attack_cat'],support=n,precision=float(row['precision']),
                         recall=float(row['recall']),f1=float(row['f1']),correct=correct,
                         recall_ci=wilson(correct,n),binary_recall=float(binary[row['attack_cat']]['attack_flag_rate'])))
    result=dict(
        analysis_type='Post-hoc descriptive calculations on one frozen run; no refitting or threshold selection.',
        interval_assumption='Independent Bernoulli rows conditional on fitted model and fixed partition; not cluster-robust or deployment intervals.',
        confusion_and_intervals=rows,rare_categories=rare,
        prevalence_sensitivity=dict(target_prevalence=prevalence,source_observed_f1=float(source['f1']),
             source_rates_target_prevalence_f1=source_reweighted,target_observed_f1=float(target['f1']),
             prevalence_component=float(source['f1'])-source_reweighted,
             remaining_component=source_reweighted-float(target['f1']),
             all_attack_target_f1=2*prevalence/(1+prevalence),
             interpretation='Sequential accounting at fixed source recall/FPR; not a causal decomposition.'),
        phishing_zero_fp_upper_one_sided_95=1-.05**(1/neg),
        input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (ROOT/'report/research_analysis.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result

if __name__=='__main__':
    r=analyze()
    print(json.dumps({k:v for k,v in r.items() if k not in ['rare_categories','input_sha256']},indent=2))
