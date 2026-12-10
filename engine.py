"""Deterministic educational simulator; units: W, Wh, km/h, hours."""
from dataclasses import dataclass, asdict
import math

@dataclass(frozen=True)
class Mission:
    title: str
    story: str
    sun_hours: float
    night_hours: float
    sunlight: float
    distance: float
    budget: int

MISSIONS = [
    Mission('01 · Первый сигнал', 'Доставьте датчик на станцию и поддержите связь ночью.', 4, 2, 1.0, 8, 1050),
    Mission('02 · Пылевой фронт', 'Пыль уменьшает выработку. Пересоберите энергосистему.', 4, 3, 0.65, 12, 1450),
    Mission('03 · Дальняя экспедиция', 'Пройдите длинный маршрут и сохраните питание ночью.', 5, 4, 0.8, 20, 1800),
]

def simulate(mission_index, panels, batteries, speed):
    if mission_index not in range(3): raise ValueError('Неизвестная миссия')
    if isinstance(panels, bool) or int(panels) != panels or not 1 <= panels <= 10:
        raise ValueError('Панели: целое число от 1 до 10')
    if isinstance(batteries, bool) or int(batteries) != batteries or not 1 <= batteries <= 8:
        raise ValueError('Батареи: целое число от 1 до 8')
    if not math.isfinite(speed) or not 1 <= speed <= 6: raise ValueError('Скорость: 1–6 км/ч')
    m = MISSIONS[mission_index]
    travel_time = m.distance / speed
    generation = panels * 40 * m.sunlight * m.sun_hours
    drive = (12 + 2 * speed**2) * travel_time
    day_load = 10 * m.sun_hours + drive
    day_surplus = generation - day_load
    capacity = batteries * 100
    stored = min(capacity, max(0, day_surplus))
    night_load = 20 * m.night_hours
    balance = stored - night_load
    cost = panels * 180 + batteries * 120
    checks = {'Дневной баланс': day_surplus >= 0, 'Энергия на ночь': balance >= -1e-8,
              'Маршрут до заката': travel_time <= m.sun_hours, 'Бюджет': cost <= m.budget}
    return dict(generation=round(generation, 2), drive=round(drive, 2), day_load=round(day_load, 2),
                day_surplus=round(day_surplus, 2), stored=round(stored, 2), night_load=night_load,
                balance=round(balance, 2), cost=cost, travel_time=round(travel_time, 2),
                capacity=capacity, checks=checks, success=all(checks.values()))

def features_from_log(log):
    """Summarize last 20 trials, using only within-mission transitions."""
    if not log: raise ValueError('Нужна хотя бы одна попытка')
    rows = log[-20:]
    transitions = [r for r in rows if r['changed_parameters'] >= 0]
    return {
        'prediction_error_pct': min(200., sum(r['prediction_error_pct'] for r in rows)/len(rows)),
        'controlled_change_ratio': sum(r['changed_parameters'] == 1 for r in transitions)/len(transitions) if transitions else 0.,
        'success_rate': sum(r['success'] for r in rows)/len(rows),
        'hint_rate': sum(r['hint_used'] for r in rows)/len(rows),
    }

PRE_QUIZ = [
 ('Мощность панели 40 Вт. Энергия за 3 часа?', ['120 Вт·ч', '13,3 Вт·ч', '43 Вт·ч'], 0),
 ('При скорости 3 км/ч путь 12 км займёт…', ['36 ч', '4 ч', '9 ч'], 1),
 ('Как проверить влияние числа панелей?', ['Менять всё сразу', 'Менять только панели', 'Не записывать результаты'], 1),
 ('Батарея хранит 100 Вт·ч, ночная нагрузка 60 Вт·ч. Остаток?', ['160 Вт·ч', '60 Вт·ч', '40 Вт·ч'], 2),
 ('Система работает, но дороже бюджета. Проект выполнен?', ['Да', 'Нет, требуется доработка', 'Бюджет не относится к STEM'], 1),
]
POST_QUIZ = [
 ('Панель выдаёт 30 Вт в течение 4 часов. Энергия?', ['7,5 Вт·ч', '120 Вт·ч', '34 Вт·ч'], 1),
 ('Маршрут 15 км при скорости 5 км/ч займёт…', ['3 ч', '75 ч', '10 ч'], 0),
 ('Как проверить влияние скорости на расход?', ['Изменить только скорость', 'Одновременно изменить батарею', 'Смотреть лишь на баллы'], 0),
 ('Накоплено 90 Вт·ч, ночью потрачено 50 Вт·ч. Осталось…', ['140 Вт·ч', '50 Вт·ч', '40 Вт·ч'], 2),
 ('Как обосновать выбор проекта?', ['Красивым названием', 'Числом попыток', 'Расчётами энергии, времени и стоимости'], 2),
]
