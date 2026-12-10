"""
PROYECTO ACADÉMICO: PERCEPTRÓN SIMPLE Y COMPUERTAS LÓGICAS (AND / OR)

Descripción:
    Implementación desde cero de un perceptrón clásico de una sola neurona
    (modelo de Rosenblatt, 1958) capaz de aprender las tablas de verdad de las
    compuertas lógicas linealmente separables AND (Y) y OR (O).

Nota:
    - Este programa implementa el PERCEPTRÓN CLÁSICO con función de activación
      escalón unitario (Heaviside) y la regla de aprendizaje de Rosenblatt:
          w_i(nuevo) = w_i(actual) + eta * (y - y_pred) * x_i
          b(nuevo)   = b(actual)   + eta * (y - y_pred)
    - El Error Cuadrático Medio (MSE) se calcula en cada época como métrica
      objetiva de evaluación y criterio de convergencia (MSE == 0.0).
    - A diferencia del entrenamiento por descenso del gradiente (que exige una
      función de activación diferenciable como la sigmoide para derivar el MSE),
      el perceptrón clásico actualiza sus parámetros directamente a partir del
      error discreto (y - y_pred) en {-1, 0, +1}.
    - Ademas se incluye la clase NeuronaSigmoide: una neurona con activacion
      sigmoide entrenada por DESCENSO DEL GRADIENTE minimizando el MSE
      (theta_nuevo = theta_actual - alfa * gradiente). No es el perceptron
      clasico: es una variante para mostrar el metodo de optimizacion.
"""

import argparse
import math
import random
from typing import List, Tuple


class Perceptron:
    """
    Modelo de perceptrón simple de una sola neurona para clasificación binaria.
    """

    def __init__(
        self,
        num_entradas: int = 2,
        tasa_aprendizaje: float = 0.1,
        max_epocas: int = 100,
        semilla: int = 42,
    ) -> None:
        """
        Inicializa los hiperparámetros y los parámetros entrenables (pesos y sesgo).

        Args:
            num_entradas: Número de características de entrada (2 para compuertas).
            tasa_aprendizaje: Factor eta en (0, 1] que regula el tamaño del ajuste.
            max_epocas: Límite máximo de iteraciones completas sobre el dataset.
            semilla: Semilla pseudoaleatoria para reproducibilidad experimental.
        """
        self.num_entradas = num_entradas
        self.tasa_aprendizaje = tasa_aprendizaje
        self.max_epocas = max_epocas

        # Inicialización reproducible de pesos sinápticos pequeños y sesgo (bias)
        generador = random.Random(semilla)
        self.pesos: List[float] = [
            round(generador.uniform(-0.5, 0.5), 4) for _ in range(num_entradas)
        ]
        self.sesgo: float = round(generador.uniform(-0.5, 0.5), 4)

        # Historial para trazabilidad del entrenamiento
        self.historial_mse: List[float] = []
        self.epocas_ejecutadas: int = 0
        self.convergio: bool = False

    def suma_ponderada(self, entradas: List[int]) -> float:
        """
        Calcula el potencial de activación (combinación lineal):
            z = sum(w_i * x_i) + b
        """
        if len(entradas) != self.num_entradas:
            raise ValueError(
                f"Se esperaban {self.num_entradas} entradas, pero se recibieron {len(entradas)}."
            )
        z = sum(w * x for w, x in zip(self.pesos, entradas)) + self.sesgo
        return z

    @staticmethod
    def funcion_activacion(z: float) -> int:
        """
        Función de activación escalón unitario (Heaviside):
            f(z) = 1 si z >= 0
            f(z) = 0 si z <  0
        """
        return 1 if z >= 0.0 else 0

    def predecir(self, entradas: List[int]) -> int:
        """
        Genera la salida binaria (0 o 1) a partir de los pesos y el sesgo aprendidos.
        """
        z = self.suma_ponderada(entradas)
        return self.funcion_activacion(z)

    @staticmethod
    def calcular_mse(salidas_esperadas: List[int], salidas_obtenidas: List[int]) -> float:
        """
        Calcula el Error Cuadrático Medio (Mean Squared Error):
            MSE = (1 / n) * sum((y_i - y_pred_i)^2)
        """
        n = len(salidas_esperadas)
        if n == 0:
            return 0.0
        suma_errores_cuadraticos = sum(
            (y_real - y_pred) ** 2
            for y_real, y_pred in zip(salidas_esperadas, salidas_obtenidas)
        )
        return suma_errores_cuadraticos / n

    def entrenar(
        self,
        datos_entrada: List[List[int]],
        salidas_esperadas: List[int],
        verbose: bool = True,
    ) -> None:
        """
        Entrena el perceptrón ajustando pesos y sesgo mediante la regla de Rosenblatt
        hasta alcanzar convergencia (MSE == 0) o agotar el máximo de épocas.
        """
        self.historial_mse.clear()
        self.convergio = False
        self.epocas_ejecutadas = 0

        if verbose:
            print(f"Parámetros iniciales -> Pesos: {self.pesos}, Sesgo: {self.sesgo}")
            print("-" * 72)

        for epoca in range(1, self.max_epocas + 1):
            self.epocas_ejecutadas = epoca

            # Recorrido por cada patrón de entrenamiento (x1, x2) -> y
            for entradas, y_esperada in zip(datos_entrada, salidas_esperadas):
                y_predicha = self.predecir(entradas)
                error = y_esperada - y_predicha

                # Si existe discrepancia (error != 0), se actualizan pesos y sesgo
                if error != 0:
                    for i in range(self.num_entradas):
                        self.pesos[i] += self.tasa_aprendizaje * error * entradas[i]
                    self.sesgo += self.tasa_aprendizaje * error

            # Evaluación del modelo al finalizar la época sobre toda la tabla de verdad
            predicciones_epoca = [self.predecir(x) for x in datos_entrada]
            mse_epoca = self.calcular_mse(salidas_esperadas, predicciones_epoca)
            self.historial_mse.append(mse_epoca)

            if verbose:
                pesos_fmt = [round(w, 4) for w in self.pesos]
                print(
                    f"Época {epoca:02d} | Pesos: {pesos_fmt} | "
                    f"Sesgo: {round(self.sesgo, 4):+.4f} | MSE: {mse_epoca:.4f}"
                )

            # Criterio de parada: error cuadrático medio igual a cero
            if mse_epoca == 0.0:
                self.convergio = True
                if verbose:
                    print("-" * 72)
                    print(
                        f"[OK] Entrenamiento finalizado correctamente: convergencia "
                        f"alcanzada en la época {epoca} (MSE = 0.0000)."
                    )
                break

        if not self.convergio and verbose:
            print("-" * 72)
            print(
                f"[AVISO] Se alcanzó el límite de {self.max_epocas} épocas sin "
                f"convergencia total (MSE final = {self.historial_mse[-1]:.4f})."
            )


class NeuronaSigmoide:
    """Neurona sigmoide entrenada por DESCENSO DEL GRADIENTE sobre el MSE."""

    def __init__(self, tasa_aprendizaje: float = 2.0, max_epocas: int = 20000,
                 tolerancia: float = 0.01, semilla: int = 42) -> None:
        self.tasa_aprendizaje = tasa_aprendizaje
        self.max_epocas = max_epocas
        self.tolerancia = tolerancia
        generador = random.Random(semilla)
        self.pesos: List[float] = [generador.uniform(-0.5, 0.5) for _ in range(2)]
        self.sesgo: float = generador.uniform(-0.5, 0.5)
        self.historial_mse: List[float] = []
        self.convergio = False

    @staticmethod
    def sigmoide(z: float) -> float:
        """sigma(z) = 1 / (1 + e^(-z)); derivada: sigma(z) * (1 - sigma(z))."""
        return 1.0 / (1.0 + math.exp(-z))

    def salida(self, x: List[int]) -> float:
        """y_pred = sigma(w1*x1 + w2*x2 + b), un valor continuo en (0, 1)."""
        z = sum(w * xi for w, xi in zip(self.pesos, x)) + self.sesgo
        return self.sigmoide(z)

    def predecir(self, x: List[int]) -> int:
        """Umbral 0.5 para obtener la salida binaria final."""
        return 1 if self.salida(x) >= 0.5 else 0

    def entrenar(self, datos: List[List[int]], esperadas: List[int],
                 verbose: bool = True, mostrar_cada: int = 100) -> None:
        n = len(datos)
        for epoca in range(1, self.max_epocas + 1):
            salidas = [self.salida(x) for x in datos]
            # Funcion de costo J = MSE = (1/n) * suma((y - y_pred)^2)
            mse = sum((y - s) ** 2 for y, s in zip(esperadas, salidas)) / n
            self.historial_mse.append(mse)
            correctas = all(self.predecir(x) == y for x, y in zip(datos, esperadas))
            if verbose and (epoca == 1 or epoca % mostrar_cada == 0):
                print(f"Época {epoca:5d} | MSE: {mse:.6f} | "
                      f"Pesos: {[round(w, 4) for w in self.pesos]} | Sesgo: {self.sesgo:+.4f}")
            if mse < self.tolerancia and correctas:
                self.convergio = True
                if verbose:
                    print(f"[OK] Convergencia en la época {epoca} (MSE = {mse:.6f}).")
                break

            # Gradiente del MSE (regla de la cadena):
            #   dJ/dw_j = (2/n) * suma((y_pred - y) * y_pred * (1 - y_pred) * x_j)
            #   dJ/db   = (2/n) * suma((y_pred - y) * y_pred * (1 - y_pred))
            grad_w = [0.0, 0.0]
            grad_b = 0.0
            for x, y, s in zip(datos, esperadas, salidas):
                delta = (2.0 / n) * (s - y) * s * (1.0 - s)
                for j in range(2):
                    grad_w[j] += delta * x[j]
                grad_b += delta

            # Descenso del gradiente: theta_nuevo = theta_actual - alfa * gradiente
            for j in range(2):
                self.pesos[j] -= self.tasa_aprendizaje * grad_w[j]
            self.sesgo -= self.tasa_aprendizaje * grad_b


def evaluar_compuerta(
    nombre_compuerta: str,
    entradas: List[List[int]],
    salidas_esperadas: List[int],
    tasa_aprendizaje: float = 0.1,
    semilla: int = 42,
) -> Perceptron:
    """
    Construye, entrena y evalúa un perceptrón para una compuerta lógica específica.
    """
    print("=" * 72)
    print(f"ENTRENAMIENTO DEL PERCEPTRÓN PARA LA COMPUERTA LÓGICA: {nombre_compuerta}")
    print("=" * 72)

    modelo = Perceptron(
        num_entradas=2,
        tasa_aprendizaje=tasa_aprendizaje,
        max_epocas=100,
        semilla=semilla,
    )
    modelo.entrenar(entradas, salidas_esperadas, verbose=True)

    # Resultados finales
    pesos_finales = [round(w, 4) for w in modelo.pesos]
    sesgo_final = round(modelo.sesgo, 4)

    print("\n--- PARÁMETROS FINALES APRENDIDOS ---")
    print(f"Peso w1 : {pesos_finales[0]:+.4f}")
    print(f"Peso w2 : {pesos_finales[1]:+.4f}")
    print(f"Sesgo b : {sesgo_final:+.4f}")
    print(
        f"Ecuación de frontera de decisión: "
        f"({pesos_finales[0]:+.4f})*x1 + ({pesos_finales[1]:+.4f})*x2 + ({sesgo_final:+.4f}) = 0"
    )

    # Evaluación de las 4 combinaciones binarias posibles
    print(f"\n--- TABLA DE VERDAD Y COMPARACIÓN ({nombre_compuerta}) ---")
    print(f"{'x1':^6} | {'x2':^6} | {'z = w·x + b':^13} | {'Esperado (y)':^14} | {'Obtenido (ŷ)':^14} | {'Estado':^10}")
    print("-" * 72)

    predicciones_finales: List[int] = []
    for x, y_esp in zip(entradas, salidas_esperadas):
        z_val = modelo.suma_ponderada(x)
        y_obt = modelo.predecir(x)
        predicciones_finales.append(y_obt)
        estado = "CORRECTO" if y_esp == y_obt else "ERROR"
        print(
            f"{x[0]:^6} | {x[1]:^6} | {z_val:^+13.4f} | {y_esp:^14} | {y_obt:^14} | {estado:^10}"
        )

    mse_final = modelo.calcular_mse(salidas_esperadas, predicciones_finales)
    print("-" * 72)
    print(f"Error Cuadrático Medio (MSE) final: {mse_final:.4f}\n")

    return modelo


def modo_interactivo(modelo_and: Perceptron, modelo_or: Perceptron) -> None:
    """
    Permite al usuario ingresar dos entradas binarias (0 o 1) por consola para
    consultar la predicción de ambos perceptrones ya entrenados.
    """
    print("=" * 72)
    print("MODO INTERACTIVO DE PRUEBA (Ingrese 'q' para salir)")
    print("=" * 72)
    while True:
        dato1 = input("Ingrese el valor binario de x1 (0 o 1): ").strip().lower()
        if dato1 == "q":
            break
        dato2 = input("Ingrese el valor binario de x2 (0 o 1): ").strip().lower()
        if dato2 == "q":
            break

        if dato1 not in {"0", "1"} or dato2 not in {"0", "1"}:
            print("[Error] Entrada inválida. Solo se permiten valores binarios 0 o 1.\n")
            continue

        x = [int(dato1), int(dato2)]
        pred_and = modelo_and.predecir(x)
        pred_or = modelo_or.predecir(x)
        print(f"Entradas ({x[0]}, {x[1]}) -> Predicción AND: {pred_and} | Predicción OR: {pred_or}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Perceptrón simple de una neurona para compuertas lógicas AND y OR."
    )
    parser.add_argument(
        "--interactivo",
        action="store_true",
        help="Activa el ingreso manual de entradas binarias (0 y 1) tras el entrenamiento.",
    )
    args = parser.parse_args()

    # Conjunto de las cuatro combinaciones posibles de dos entradas binarias
    entradas_binarias: List[List[int]] = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]

    # Salidas esperadas para cada compuerta lógica
    salidas_and: List[int] = [0, 0, 0, 1]
    salidas_or: List[int] = [0, 1, 1, 1]

    # Entrenamiento y evaluación de ambos modelos
    perceptron_and = evaluar_compuerta(
        nombre_compuerta="AND (Y)",
        entradas=entradas_binarias,
        salidas_esperadas=salidas_and,
        tasa_aprendizaje=0.1,
        semilla=42,
    )

    perceptron_or = evaluar_compuerta(
        nombre_compuerta="OR (O)",
        entradas=entradas_binarias,
        salidas_esperadas=salidas_or,
        tasa_aprendizaje=0.1,
        semilla=42,
    )

    # Descenso del gradiente sobre el MSE (neurona sigmoide)
    for nombre, salidas in [("AND (Y)", salidas_and), ("OR (O)", salidas_or)]:
        print("=" * 72)
        print(f"DESCENSO DEL GRADIENTE (NEURONA SIGMOIDE): {nombre}")
        print("=" * 72)
        neurona = NeuronaSigmoide()
        neurona.entrenar(entradas_binarias, salidas)
        print("Predicciones:", [neurona.predecir(x) for x in entradas_binarias],
              "| Esperado:", salidas, "\n")

    if args.interactivo:
        modo_interactivo(perceptron_and, perceptron_or)


if __name__ == "__main__":
    main()