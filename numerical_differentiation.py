import os
import numpy as np
import matplotlib.pyplot as plt

# Создаем папку img, если она не существует
os.makedirs("img", exist_ok=True)

# Функция для закрытия всех окон по нажатию Esc или Q
def close_all_windows(event):
    if event.key in ("escape", "q", "Q", "й", "Й"):
        plt.close("all")

# Точка, в которой вычисляется производная
x0 = 1.0

# Массив шагов h_n = 2 / 2^n для n = 1..21
n = np.arange(1, 22)
h = 2.0 / (2.0 ** n)

# Список функций и их точных аналитических производных
functions = [
    (
        r"$f(x) = \sin(x^2)$",
        lambda x: np.sin(x**2),
        lambda x: 2 * x * np.cos(x**2)
    ),
    (
        r"$f(x) = \cos(\sin(x))$",
        lambda x: np.cos(np.sin(x)),
        lambda x: -np.sin(np.sin(x)) * np.cos(x)
    ),
    (
        r"$f(x) = \exp(\sin(\cos(x)))$",
        lambda x: np.exp(np.sin(np.cos(x))),
        lambda x: np.exp(np.sin(np.cos(x))) * np.cos(np.cos(x)) * (-np.sin(x))
    ),
    (
        r"$f(x) = \ln(x + 3)$",
        lambda x: np.log(x + 3.0),
        lambda x: 1.0 / (x + 3.0)
    ),
    (
        r"$f(x) = (x + 3)^{0.5}$",
        lambda x: np.sqrt(x + 3.0),
        lambda x: 0.5 / np.sqrt(x + 3.0)
    )
]

# 5 методов численного дифференцирования
methods = [
    (
        "Метод 1: Правая разность O(h)",
        lambda f, x, h: (f(x + h) - f(x)) / h
    ),
    (
        "Метод 2: Левая разность O(h)",
        lambda f, x, h: (f(x) - f(x - h)) / h
    ),
    (
        "Метод 3: Центральная разность O(h^2)",
        lambda f, x, h: (f(x + h) - f(x - h)) / (2.0 * h)
    ),
    (
        "Метод 4: 4-й порядок точности O(h^4)",
        lambda f, x, h: (4.0 / 3.0) * (f(x + h) - f(x - h)) / (2.0 * h)
                        - (1.0 / 3.0) * (f(x + 2.0 * h) - f(x - 2.0 * h)) / (4.0 * h)
    ),
    (
        "Метод 5: 6-й порядок точности O(h^6)",
        lambda f, x, h: (3.0 / 2.0) * (f(x + h) - f(x - h)) / (2.0 * h)
                        - (3.0 / 5.0) * (f(x + 2.0 * h) - f(x - 2.0 * h)) / (4.0 * h)
                        + (1.0 / 10.0) * (f(x + 3.0 * h) - f(x - 3.0 * h)) / (6.0 * h)
    )
]

# Построение 5 графиков в отдельных окнах
for idx, (title, f, df_exact) in enumerate(functions, start=1):
    fig = plt.figure(num=f"График {idx}: {title}", figsize=(9, 6))
    fig.canvas.mpl_connect("key_press_event", close_all_windows)
    
    exact_val = df_exact(x0)
    
    for method_name, method_func in methods:
        approx_val = method_func(f, x0, h)
        abs_error = np.abs(approx_val - exact_val)
        
        # Построение в логарифмическом масштабе по обеим осям
        plt.loglog(h, abs_error, marker='o', markersize=4, label=method_name)
    
    plt.title(f"Зависимость абсолютной погрешности от шага h для {title} (x = {x0})")
    plt.xlabel("Шаг дифференцирования h (log scale)")
    plt.ylabel("Абсолютная погрешность |f'_числ - f'_точн| (log scale)")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    
    # Сохранение графика в папку img
    plt.savefig(f"img/graph_{idx}.png", dpi=300)

# Отобразить все 5 окон одновременно
plt.show()
