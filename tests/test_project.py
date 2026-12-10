import sys
from pathlib import Path
import unittest
import tempfile
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import simulate,features_from_log,PRE_QUIZ,POST_QUIZ
from ml_model import train_and_evaluate,predict_frame,validate_features,FEATURES,ROOT
from streamlit.testing.v1 import AppTest

class LogicTests(unittest.TestCase):
    def test_reference_physics(self):
        r=simulate(0,2,1,2)
        self.assertEqual(r['generation'],320)
        self.assertEqual(r['day_load'],120)
        self.assertEqual(r['stored'],100)
        self.assertEqual(r['balance'],60)
        self.assertTrue(r['success'])
        self.assertFalse(simulate(0,1,1,1)['success'])
        self.assertFalse(simulate(0,10,8,2)['success'])
    def test_all_missions_solvable(self):
        for m in range(3):
            self.assertTrue(any(simulate(m,p,b,v)['success'] for p in range(1,11) for b in range(1,9) for v in [1,2,3,4,5,6]))
    def test_bad_csv(self):
        good=pd.DataFrame([[20,.4,.5,.1]],columns=FEATURES)
        for value in [np.nan,np.inf,-1,201,'text']:
            bad=good.copy().astype(object);bad.iloc[0,0]=value
            with self.assertRaises(ValueError):validate_features(bad)
        with self.assertRaises(ValueError): validate_features(good.drop(columns=FEATURES[1]))
        with self.assertRaises(ValueError): validate_features(good.iloc[:0])
    def test_holdout(self):
        model,metrics,result=train_and_evaluate()
        self.assertEqual(len(result),150)
        self.assertEqual(metrics['train_n'],450)
        self.assertGreater(metrics['accuracy'],metrics['baseline_accuracy'])
        self.assertEqual(len(predict_frame(model,pd.read_csv(ROOT/'data/demo_examples.csv'))),3)
        self.assertGreater((~result.correct).sum(),0)
    def test_transition_summary(self):
        log=[dict(prediction_error_pct=10,changed_parameters=-1,success=True,hint_used=False),
             dict(prediction_error_pct=30,changed_parameters=1,success=False,hint_used=True),
             dict(prediction_error_pct=20,changed_parameters=0,success=True,hint_used=False)]
        f=features_from_log(log)
        self.assertEqual(f['controlled_change_ratio'],.5)
        self.assertEqual(f['prediction_error_pct'],20)
        self.assertAlmostEqual(f['success_rate'],2/3)

class AppTests(unittest.TestCase):
    def setUp(self):
        self.at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    def assert_clean(self):
        self.assertEqual(len(self.at.exception),0,str(self.at.exception))
    def navigate(self,name):
        self.at.sidebar.radio[0].set_value(name).run();self.assert_clean()
    def button(self,label):
        return next(b for b in self.at.button if b.label==label)
    def test_full_game(self):
        self.assert_clean()
        self.navigate('Миссии');self.assertIn('Сначала',self.at.info[0].value)
        self.navigate('До игры')
        for i,(_,opts,correct) in enumerate(PRE_QUIZ): self.at.radio(key=f'pre_{i}').set_value(opts[correct])
        self.button('Завершить тест').click().run();self.assert_clean()
        self.assertEqual(self.at.session_state['quiz_scores']['pre'],5)
        self.navigate('Миссии')
        for idx in range(3):
            self.at.selectbox[0].set_value(idx).run()
            # Deterministically search valid designs from the declared simulator.
            p,b,v=next((p,b,v) for p in range(1,11) for b in range(1,9) for v in [1.,2.,3.,4.,5.,6.] if simulate(idx,p,b,v)['success'])
            self.at.slider(key=f'panels_{idx}').set_value(p)
            self.at.slider(key=f'batteries_{idx}').set_value(b)
            self.at.slider(key=f'speed_{idx}').set_value(v)
            self.at.number_input(key=f'expected_{idx}').set_value(simulate(idx,p,b,v)['balance'])
            self.at.text_input(key=f'hypothesis_{idx}').set_value('Проверяю энергетический баланс выбранной конфигурации.')
            self.button('▶ Провести испытание').click().run();self.assert_clean()
            self.at.text_area[0].set_value('Выработка покрывает дневной расход и ночь. Стоимость ниже бюджета; время пути укладывается в световой день.')
            self.button('Завершить миссию · +100 XP').click().run();self.assert_clean()
        self.assertEqual(self.at.session_state['completed'],[0,1,2])
        self.navigate('Мои результаты')
        for i,(_,opts,correct) in enumerate(POST_QUIZ): self.at.radio(key=f'post_{i}').set_value(opts[correct])
        self.button('Завершить тест').click().run();self.assert_clean()
        self.assertEqual(self.at.session_state['quiz_scores']['post'],5)
        self.navigate('Аналитика и ЖИ')
        for i in range(3):self.at.selectbox[0].set_value(i).run();self.assert_clean()
        self.navigate('О проекте')
    def test_invalid_submission_and_failure(self):
        self.at.session_state['quiz_scores']={'pre':2}
        self.navigate('Миссии')
        self.button('▶ Провести испытание').click().run()
        self.assertEqual(len(self.at.session_state['log']),0)
        self.at.slider(key='panels_0').set_value(1)
        self.at.slider(key='speed_0').set_value(1.)
        self.at.text_input(key='hypothesis_0').set_value('Проверяю самый дешёвый вариант системы.')
        self.button('▶ Провести испытание').click().run();self.assert_clean()
        self.assertFalse(self.at.session_state['log'][0]['success'])
        self.assertEqual(self.at.session_state['completed'],[])

if __name__=='__main__': unittest.main(verbosity=2)
