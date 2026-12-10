from datetime import datetime, timezone
import json
import pandas as pd
import streamlit as st
from engine import MISSIONS, PRE_QUIZ, POST_QUIZ, simulate, features_from_log
from ml_model import ROOT, FEATURES, LABELS, NAMES, ACTIONS, train_and_evaluate, predict_frame

st.set_page_config(page_title='STEM Quest · Энергия марсохода', page_icon='🚀', layout='wide')
st.markdown('''<style>
.block-container{max-width:1180px;padding-top:2rem}
h1,h2,h3{letter-spacing:-.025em}
.hero{background:linear-gradient(120deg,#102347,#1b4b9b);padding:30px;border-radius:22px;color:white;margin-bottom:22px}
.hero h1{color:white;margin:4px 0 8px;font-size:2.4rem}.hero p{color:#dbeafe;margin:0}
.tag{font-size:.8rem;letter-spacing:.14em;color:#93c5fd}
div[data-testid="stMetric"]{background:white;border:1px solid #dbe5f5;border-radius:16px;padding:18px}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return train_and_evaluate()

model,metrics,benchmark=load_model()
for key, default in {'log':[], 'completed':[], 'quiz_scores':{}, 'reflections':{}, 'last_results':{}}.items():
    if key not in st.session_state: st.session_state[key]=default
S=st.session_state

with st.sidebar:
    st.title('🚀 STEM Quest')
    st.caption('Энергия марсохода')
    page=st.radio('Раздел', ['Старт','До игры','Миссии','Мои результаты','Аналитика и ЖИ','О проекте'])
    st.divider()
    st.metric('Опыт экспедиции', f'{len(S.completed)*100} XP')
    st.progress(len(S.completed)/3, text=f'Миссии: {len(S.completed)} / 3')
    st.caption('Без регистрации и API-ключей. Результаты хранятся в текущей сессии. Скачайте CSV до закрытия вкладки.')


def csv_bytes(frame):
    return frame.to_csv(index=False).encode('utf-8-sig')


def quiz(kind):
    questions=PRE_QUIZ if kind=='pre' else POST_QUIZ
    key='Входной' if kind=='pre' else 'Итоговый'
    if kind in S.quiz_scores:
        st.success(f'{key} тест: {S.quiz_scores[kind]} из 5. Результат зафиксирован в этой сессии.')
        return
    with st.form(f'quiz_{kind}'):
        answers=[st.radio(q,opts,index=None,key=f'{kind}_{i}') for i,(q,opts,_) in enumerate(questions)]
        submitted=st.form_submit_button('Завершить тест',type='primary')
    if submitted:
        if any(a is None for a in answers): st.warning('Ответьте на все пять вопросов.')
        else:
            S.quiz_scores[kind]=sum(a==opts[correct] for a,(_,opts,correct) in zip(answers,questions))
            st.rerun()


def show_feedback(features):
    prediction=predict_frame(model,pd.DataFrame([features])).iloc[0]
    label=prediction['prediction']
    st.subheader(NAMES[label])
    st.write(ACTIONS[label])
    st.caption(f'Доля класса в листе дерева: {prediction.leaf_share:.0%}. Это не калиброванная вероятность и не оценка способностей.')
    st.dataframe(pd.DataFrame([features]),hide_index=True,width='stretch')
    st.info('Модель обучена на синтетических профилях. Рекомендацию нужно сопоставить с журналом, расчётом и объяснением обучающегося.')

if page=='Старт':
    st.markdown('''<div class="hero"><div class="tag">GAME-BASED STEM LEARNING</div>
    <h1>Энергия для новой экспедиции</h1><p>Спроектируйте марсоход. Рассчитайте энергию. Проверьте гипотезу.</p></div>''',unsafe_allow_html=True)
    st.write('Вы — инженер экспедиции. Нужно доставить датчики, обеспечить связь ночью и уложиться в бюджет. Каждая попытка — небольшой эксперимент: сначала прогноз, затем испытание и объяснение результата.')
    cols=st.columns(3)
    for c,m in zip(cols,MISSIONS):
        with c:
            with st.container(border=True):
                st.subheader(m.title)
                st.write(m.story)
                st.caption(f'Маршрут {m.distance:g} км · бюджет {m.budget} ед.')
    st.subheader('Как пройти экспедицию')
    st.write('1. Откройте «До игры» и пройдите входной тест.\n2. В «Миссиях» выберите конфигурацию, спрогнозируйте остаток энергии и запустите испытание.\n3. После успешного испытания объясните результат и откройте следующую миссию.\n4. Пройдите итоговый тест и скачайте результаты.')
    st.caption('Учебный прототип для 9–10 классов. Параметры условные: это модель энергосистемы, а не реалистичный расчёт марсианского аппарата.')

elif page=='До игры':
    st.title('До первого испытания')
    st.write('Пять вопросов помогут зафиксировать исходный результат. Тест не влияет на игровую награду.')
    quiz('pre')
    with st.expander('Учебная справка: энергия, время и стоимость'):
        st.markdown('''**Мощность** измеряется в ваттах (Вт), **энергия** — в ватт-часах (Вт·ч).

- Выработка: число панелей × 40 Вт × коэффициент освещения × часы света.
- Время пути: расстояние / скорость.
- Двигатель: (12 + 2 × скорость²) Вт; расход = мощность × время пути.
- Дневная аппаратура: 10 Вт × часы света; ночная: 20 Вт × часы ночи.
- Накопленная энергия: минимум из ёмкости батарей и положительного дневного избытка.
- Остаток после ночи: накопленная энергия − ночной расход.
- Стоимость: 180 × панели + 120 × батареи.

Батареи изначально пустые. В этой упрощённой модели энергия учитывается суммарно за день; потери и изменение освещённости внутри дня не моделируются.''')

elif page=='Миссии':
    st.title('Центр управления экспедицией')
    if 'pre' not in S.quiz_scores:
        st.info('Сначала пройдите входной тест в разделе «До игры».')
        st.stop()
    available=list(range(min(len(S.completed)+1,3)))
    idx=st.selectbox('Миссия',available,format_func=lambda i:MISSIONS[i].title)
    m=MISSIONS[idx]
    st.write(m.story)
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Маршрут',f'{m.distance:g} км')
    c2.metric('Свет / ночь',f'{m.sun_hours:g} / {m.night_hours:g} ч')
    c3.metric('Освещение',f'{m.sunlight:.0%}')
    c4.metric('Бюджет',f'{m.budget} ед.')
    st.caption('Панель: 40 Вт, 180 ед. Батарея: 100 Вт·ч, 120 ед. День: 10 Вт. Ночь: 20 Вт.')
    hint=st.checkbox('Показать подсказку для этой попытки',key=f'hint_{idx}')
    if hint:
        st.info('Начните со скорости: маршрут должен завершиться за световой день. Затем рассчитайте расход, подберите панели и проверьте ёмкость батарей. В следующем испытании меняйте только один параметр.')
    with st.expander('Формулы для прогноза'):
        st.code('t = расстояние / скорость\nE_день = 10 × часы_света + (12 + 2 × скорость²) × t\nE_панели = панели × 40 × освещение × часы_света\nE_накоплено = min(батареи × 100, max(0, E_панели − E_день))\nОстаток = E_накоплено − 20 × часы_ночи')
    with st.form(f'trial_{idx}'):
        a,b,c=st.columns(3)
        panels=a.slider('Солнечные панели',1,10,2,key=f'panels_{idx}')
        batteries=b.slider('Батарейные блоки',1,8,1,key=f'batteries_{idx}')
        speed=c.slider('Скорость, км/ч',1.,6.,2.,.5,key=f'speed_{idx}')
        expected=st.number_input('Ваш прогноз остатка после ночи, Вт·ч',min_value=-1000.,max_value=1000.,value=0.,step=5.,key=f'expected_{idx}')
        hypothesis=st.text_input('Что проверяете и какой результат ожидаете?',max_chars=500,key=f'hypothesis_{idx}')
        submitted=st.form_submit_button('▶ Провести испытание',type='primary')
    if submitted:
        if len(hypothesis.strip()) < 10:
            st.warning('Запишите гипотезу хотя бы одним коротким предложением (от 10 символов).')
        else:
            r=simulate(idx,panels,batteries,speed)
            previous=next((x for x in reversed(S.log) if x['mission']==idx),None)
            changed=sum(previous[k]!=v for k,v in [('panels',panels),('batteries',batteries),('speed',speed)]) if previous else -1
            # Normalize by night demand, so zero balance has a defined error.
            error=abs(expected-r['balance'])/max(r['night_load'],1)*100
            row=dict(trial=len(S.log)+1, timestamp=datetime.now(timezone.utc).isoformat(),mission=idx,
                     panels=panels,batteries=batteries,speed=speed,expected_balance=expected,
                     actual_balance=r['balance'],prediction_error_pct=round(min(200,error),4),
                     changed_parameters=changed,success=r['success'],hint_used=hint,
                     hypothesis=hypothesis.strip())
            S.log.append(row)
            S.last_results[idx]=r
    if idx in S.last_results:
        r=S.last_results[idx]
        st.subheader('Последнее испытание')
        cols=st.columns(3)
        cols[0].metric('Остаток после ночи',f'{r["balance"]:g} Вт·ч')
        cols[1].metric('Время маршрута',f'{r["travel_time"]:g} ч')
        cols[2].metric('Стоимость',f'{r["cost"]} ед.')
        st.dataframe(pd.DataFrame({'Условие':list(r['checks']),'Выполнено':list(r['checks'].values())}),hide_index=True,width='stretch')
        st.bar_chart(pd.DataFrame({'Энергия, Вт·ч':[r['generation'],r['day_load'],r['stored'],r['night_load']]},index=['Выработка','Дневной расход','Накоплено','Ночной расход']))
        if r['success']:
            st.success('Инженерные условия выполнены. Объясните решение, чтобы завершить миссию.')
            if idx not in S.completed:
                with st.form(f'reflect_{idx}'):
                    reflection=st.text_area('Почему выбранная конфигурация работает? Укажите числа и что вы изменили.',max_chars=1500)
                    finish=st.form_submit_button('Завершить миссию · +100 XP')
                if finish:
                    if len(reflection.strip())<30: st.warning('Добавьте объяснение с расчётами (от 30 символов).')
                    else:
                        S.reflections[str(idx)]=reflection.strip()
                        S.completed.append(idx)
                        st.rerun()
            else: st.success('🏅 Миссия завершена. Повторные испытания не увеличивают XP.')
        else:
            st.warning('Сравните невыполненные условия и измените конфигурацию. Неудачная попытка остаётся в журнале для анализа.')
    if S.log:
        with st.expander('Журнал текущей миссии'):
            st.dataframe(pd.DataFrame([r for r in S.log if r['mission']==idx]),hide_index=True)

elif page=='Мои результаты':
    st.title('Результаты экспедиции')
    if not S.log:
        st.info('Результаты появятся после первого испытания.')
        st.stop()
    a,b,c=st.columns(3)
    a.metric('Испытаний',len(S.log))
    b.metric('Завершено миссий',len(S.completed))
    c.metric('Опыт',f'{len(S.completed)*100} XP')
    if len(S.completed)==3:
        st.subheader('Итоговый тест')
        quiz('post')
    else: st.info('Итоговый тест откроется после трёх миссий.')
    if 'post' in S.quiz_scores:
        st.write(f'До игры: **{S.quiz_scores["pre"]}/5**. После: **{S.quiz_scores["post"]}/5**. Изменение: **{S.quiz_scores["post"]-S.quiz_scores["pre"]:+d}**.')
        st.caption('Две авторские формы теста ещё не валидированы. Разность баллов одной сессии не доказывает эффективность игры.')
    st.subheader('Обратная связь')
    if len(S.log)<3: st.info('Нужно не менее трёх попыток для предварительной рекомендации.')
    else: show_feedback(features_from_log(S.log))
    st.subheader('Скачать результаты')
    # Spreadsheet-safe free text; original text remains in JSON.
    journal=pd.DataFrame(S.log)
    journal['hypothesis']=journal.hypothesis.map(lambda t:"'"+t if t.lstrip().startswith(('=','+','-','@')) else t)
    st.download_button('Журнал попыток CSV',csv_bytes(journal),'quest_journal.csv','text/csv')
    st.download_button('Профиль для аналитики CSV',csv_bytes(pd.DataFrame([features_from_log(S.log)])),'quest_profile.csv','text/csv')
    session=dict(schema_version=1, source='session_not_research_validation', log=S.log, completed=S.completed,
                 quiz_scores=S.quiz_scores,reflections=S.reflections)
    st.download_button('Полный результат с объяснениями JSON',json.dumps(session,ensure_ascii=False,indent=2),'quest_session.json','application/json')
    st.caption('JSON — архив для преподавателя; восстановление игровой сессии из файла не предусмотрено. Сохраните файлы перед обновлением страницы.')
    st.dataframe(journal,hide_index=True,width='stretch')

elif page=='Аналитика и ЖИ':
    st.title('Рекомендации для преподавателя')
    st.warning('Демонстрационный режим: данные обучения и проверки синтетические, без сведений о реальных обучающихся. Раздел не является защищённым личным кабинетом.')
    tabs=st.tabs(['Три примера','Свой CSV','Проверка модели'])
    with tabs[0]:
        examples=pd.read_csv(ROOT/'data/demo_examples.csv')
        selection=st.selectbox('Учебный профиль',range(3),format_func=lambda i:['Трудности расчёта','Бессистемные испытания','Самостоятельная работа'][i])
        features=examples.iloc[selection][FEATURES].to_dict()
        show_feedback(features)
        result=predict_frame(model,examples)
        result['expected']=examples.expected
        result['match']=result.prediction==result.expected
        st.dataframe(result,hide_index=True,width='stretch')
        st.download_button('Скачать три примера CSV',(ROOT/'data/demo_examples.csv').read_bytes(),'demo_examples.csv','text/csv')
        st.caption('Три профиля предназначены для показа интерфейса. Метрики рассчитаны отдельно на 150 тестовых строках.')
    with tabs[1]:
        st.write('Загрузите профиль из раздела «Мои результаты» или таблицу с такими же четырьмя числовыми столбцами. Одна строка — один профиль. Используйте десятичную точку и запятую как разделитель.')
        st.code('prediction_error_pct,controlled_change_ratio,success_rate,hint_rate\n22,0.1,0.35,0.4')
        uploaded=st.file_uploader('CSV до 5 МБ, максимум 5000 строк',type=['csv'])
        if uploaded:
            try:
                if uploaded.size>5*1024*1024: raise ValueError('Файл превышает 5 МБ.')
                frame=pd.read_csv(uploaded,nrows=5001)
                result=predict_frame(model,frame)
                st.dataframe(result,hide_index=True,width='stretch')
                st.bar_chart(result.recommendation.value_counts())
                st.download_button('Скачать рекомендации',csv_bytes(result),'recommendations.csv','text/csv')
                st.caption('Посторонние столбцы не обрабатываются. Загруженные профили не дообучают модель и не сохраняются на сервере приложением.')
            except (ValueError,UnicodeError,pd.errors.ParserError) as exc:
                st.error(f'Не удалось прочитать данные: {exc}')
    with tabs[2]:
        cols=st.columns(4)
        cols[0].metric('Обучение / тест',f'{metrics["train_n"]} / {metrics["test_n"]}')
        cols[1].metric('Accuracy',f'{metrics["accuracy"]:.1%}')
        cols[2].metric('Macro-F1',f'{metrics["macro_f1"]:.3f}')
        cols[3].metric('Baseline accuracy',f'{metrics["baseline_accuracy"]:.1%}')
        st.write('DecisionTreeClassifier: глубина 4, минимум 12 строк в листе. Стратифицированное разделение 75/25, random_state=42. Параметры фиксированы; тестовая выборка не используется при обучении.')
        st.subheader('Матрица ошибок')
        st.caption('Строки — синтетическая метка, столбцы — прогноз. concepts: расчёт; planning: эксперимент; independent: самостоятельная работа.')
        st.dataframe(pd.DataFrame(metrics['confusion_matrix'],index=LABELS,columns=LABELS),width='stretch')
        st.subheader('Ошибочные прогнозы')
        wrong=benchmark[~benchmark.correct]
        st.dataframe(wrong,hide_index=True,width='stretch')
        st.write('Профили частично пересекаются: например, небольшая ошибка расчёта ещё не означает, что обучающийся планирует эксперимент. Поэтому требуется проверка объяснения преподавателем. Метка синтетического профиля тоже является допущением генератора.')
        st.download_button('Все 150 тестовых прогнозов CSV',csv_bytes(benchmark),'test_predictions.csv','text/csv')
        st.subheader('Вклад признаков в дерево')
        st.bar_chart(pd.Series(model.feature_importances_,index=FEATURES))
        st.caption('Важность признаков описывает эту модель; причинные выводы о научении по ней делать нельзя.')

elif page=='О проекте':
    st.title('Интеграция цифровых игровых технологий в STEM-образовании')
    st.write('Автор проекта: Жумажанов Амирхан Серикович. Образовательная программа: 7M01525 STEM. Учебный прототип для магистерского исследования.')
    st.subheader('Исследовательский вопрос')
    st.write('Можно ли по журналу испытаний в цифровой инженерной игре предварительно выделить потребность в поддержке расчёта энергии или планирования эксперимента?')
    st.dataframe(pd.DataFrame([
      ['Science','Энергетический баланс, мощность, расход'],['Technology','Симуляция, журнал данных, классификация'],
      ['Engineering','Подбор системы под ограничения маршрута и бюджета'],['Mathematics','Формулы, прогноз, погрешность, графики']
    ],columns=['Компонент','Действие обучающегося']),hide_index=True,width='stretch')
    st.write('Игровая механика: сюжет, три последовательно открывающиеся миссии, повторные испытания, обратная связь, 100 XP за миссию и итог экспедиции. Завершение требует работоспособной конфигурации и письменного объяснения; качество объяснения проверяет преподаватель.')
    st.subheader('Что измеряется')
    st.markdown('''- `prediction_error_pct`: средняя ошибка прогноза остатка / ночной расход × 100%, ограниченная 200% на одну попытку.
- `controlled_change_ratio`: доля переходов с изменением ровно одного параметра внутри миссии; первая попытка не входит в знаменатель. Повтор без изменения считается неконтролируемым переходом.
- `success_rate`: доля попыток с выполнением всех четырёх ограничений.
- `hint_rate`: доля попыток с включённой подсказкой.

Профиль строится по последним 20 попыткам. Без переходов доля управляемых изменений равна 0; после трёх попыток рекомендация всё ещё предварительная.''')
    st.subheader('Педагогическое применение')
    st.write('Преподаватель изучает рекомендацию вместе с журналом и объяснением, выбирает короткое упражнение и проверяет перенос на новую задачу. Для исследования эффективности игры нужны реальные данные, сопоставимые условия, внешняя рубрика и отдельная оценка до/после. Этот прототип такого эффекта пока не доказывает.')
    st.subheader('Запуск в облаке')
    st.write('Проект готов к размещению в Streamlit Community Cloud. Загрузите содержимое архива в GitHub и выберите app.py. Пошаговая инструкция находится в README.md. Публичная ссылка появится только после развёртывания в вашем аккаунте.')
