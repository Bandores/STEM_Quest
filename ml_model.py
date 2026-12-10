"""Reproducible synthetic benchmark. No external API, no pickled model."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
FEATURES = ['prediction_error_pct', 'controlled_change_ratio', 'success_rate', 'hint_rate']
LABELS = ['concepts', 'planning', 'independent']
NAMES = {'concepts':'Разобрать расчёт энергии', 'planning':'Отработать план эксперимента', 'independent':'Предложить самостоятельное усложнение'}
ACTIONS = {
 'concepts': 'Попросите обучающегося отдельно рассчитать выработку, расход и остаток энергии. Затем предложите одну новую конфигурацию без подсказки.',
 'planning': 'Сравните две соседние попытки. Предложите изменить только один параметр, заранее записать прогноз и объяснить изменение результата.',
 'independent': 'Предложите найти более дешёвую рабочую конфигурацию и подтвердить выбор двумя испытаниями. Проверьте объяснение обучающегося.',
}
BOUNDS = {'prediction_error_pct':(0,200), 'controlled_change_ratio':(0,1), 'success_rate':(0,1), 'hint_rate':(0,1)}

def validate_features(frame):
    if not 1 <= len(frame) <= 5000: raise ValueError('CSV должен содержать от 1 до 5000 строк.')
    missing = set(FEATURES) - set(frame.columns)
    if missing: raise ValueError('Нет столбцов: ' + ', '.join(sorted(missing)))
    out = frame[FEATURES].copy()
    for c, (lo,hi) in BOUNDS.items():
        out[c] = pd.to_numeric(out[c], errors='coerce')
        if not np.isfinite(out[c]).all() or not out[c].between(lo,hi).all():
            raise ValueError(f'{c}: нужны конечные числа в диапазоне [{lo}; {hi}].')
    return out

def generate_data(n=600, seed=42):
    rng = np.random.default_rng(seed)
    # Latent profiles overlap; labels are simulated support needs, not teacher judgements.
    labels = np.array(LABELS * (n//3) + LABELS[:n%3])
    rng.shuffle(labels)
    centers = {'concepts':(70,.42,.25,.65), 'planning':(24,.30,.40,.38), 'independent':(12,.78,.76,.16)}
    rows=[]
    for i,label in enumerate(labels):
        mean=centers[label]
        values=[np.clip(rng.normal(mean[0],24),0,200)]
        values += [np.clip(rng.normal(v,.20),0,1) for v in mean[1:]]
        rows.append(dict(sample_id=f'SYN-{seed}-{i:04d}', **dict(zip(FEATURES, np.round(values,4))), target=label, source='synthetic'))
    return pd.DataFrame(rows)

def train_and_evaluate():
    train=pd.read_csv(ROOT/'data/train.csv')
    test=pd.read_csv(ROOT/'data/test.csv')
    if set(train.sample_id) & set(test.sample_id): raise ValueError('Пересечение train/test')
    model=DecisionTreeClassifier(max_depth=4,min_samples_leaf=12,class_weight='balanced',random_state=42)
    model.fit(validate_features(train),train.target)
    x=validate_features(test)
    predictions=model.predict(x)
    baseline=DummyClassifier(strategy='most_frequent').fit(train[FEATURES],train.target)
    metrics={'train_n':len(train),'test_n':len(test),'accuracy':accuracy_score(test.target,predictions),
             'macro_f1':f1_score(test.target,predictions,average='macro'),
             'baseline_accuracy':accuracy_score(test.target,baseline.predict(x)),
             'baseline_macro_f1':f1_score(test.target,baseline.predict(x),average='macro'),
             'confusion_matrix':confusion_matrix(test.target,predictions,labels=LABELS).tolist(),
             'classification_report':classification_report(test.target,predictions,output_dict=True,zero_division=0)}
    result=test.copy()
    result['prediction']=predictions
    result['correct']=result.target==result.prediction
    return model,metrics,result

def predict_frame(model,frame):
    x=validate_features(frame)
    result=x.copy()
    result['prediction']=model.predict(x)
    result['recommendation']=result.prediction.map(NAMES)
    result['leaf_share']=model.predict_proba(x).max(axis=1).round(3)
    return result

if __name__=='__main__':
    import json
    from sklearn.model_selection import train_test_split
    data=generate_data()
    train,test=train_test_split(data,test_size=.25,stratify=data.target,random_state=42)
    train.to_csv(ROOT/'data/train.csv',index=False)
    test.to_csv(ROOT/'data/test.csv',index=False)
    model,metrics,result=train_and_evaluate()
    result.to_csv(ROOT/'reports/test_predictions.csv',index=False)
    (ROOT/'reports/metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    # Three new demonstration profiles, not the benchmark.
    demo=pd.DataFrame([[95,.15,.1,.8],[22,.1,.35,.4],[8,.9,.85,.1]],columns=FEATURES)
    demo['expected']=LABELS
    demo.to_csv(ROOT/'data/demo_examples.csv',index=False)
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
