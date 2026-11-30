// =========================================================
// NeuroLogic • Perceptrón IA (js/script.js)
// =========================================================

// Pesos iniciales exactos de perceptron.py con random.seed(42) y uniform(-0.5, 0.5)
const PESOS_INICIALES = {
  w1: 0.13942679845788375,
  w2: -0.47498924477733306,
  b: -0.22497068163088074
};

const TASA_APRENDIZAJE = 0.1;
const MAX_EPOCAS = 100;

const COMPUERTAS = {
  AND: [
    { x1: 0, x2: 0, y: 0 },
    { x1: 0, x2: 1, y: 0 },
    { x1: 1, x2: 0, y: 0 },
    { x1: 1, x2: 1, y: 1 }
  ],
  OR: [
    { x1: 0, x2: 0, y: 0 },
    { x1: 0, x2: 1, y: 1 },
    { x1: 1, x2: 0, y: 1 },
    { x1: 1, x2: 1, y: 1 }
  ]
};

let w1 = PESOS_INICIALES.w1;
let w2 = PESOS_INICIALES.w2;
let b = PESOS_INICIALES.b;
let entrenando = false;

const esperar = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const formatearSigno = (num) => (num >= 0 ? `+${num.toFixed(4)}` : num.toFixed(4));
const activacionEscalon = (z) => (z >= 0 ? 1 : 0);

// Renderiza tabla de verdad, pesos aprendidos y estado
function actualizarInterfaz(datos, epoca, mse, finalizado = true) {
  const tbody = document.getElementById('simTableBody');
  const paramsEl = document.getElementById('simParams');
  const statusEl = document.getElementById('simStatus');

  if (tbody) {
    tbody.innerHTML = datos
      .map((fila) => {
        const z = w1 * fila.x1 + w2 * fila.x2 + b;
        const yHat = activacionEscalon(z);
        const correcto = yHat === fila.y;

        return `
          <tr>
            <td>${fila.x1}</td>
            <td>${fila.x2}</td>
            <td>${formatearSigno(z)}</td>
            <td>${fila.y}</td>
            <td><strong>${yHat}</strong></td>
            <td style="color: ${correcto ? 'var(--emerald-ok, #10b981)' : '#f59e0b'}; font-weight: 700;">
              ${correcto ? 'CORRECTO' : 'AJUSTANDO'}
            </td>
          </tr>
        `;
      })
      .join('');
  }

  if (paramsEl) {
    paramsEl.textContent = `w1 = ${formatearSigno(w1)} | w2 = ${formatearSigno(w2)} | b = ${formatearSigno(b)}`;
  }

  if (statusEl) {
    statusEl.textContent = finalizado
      ? `Convergencia en época ${epoca} — MSE final: ${mse.toFixed(4)}`
      : `Entrenando época ${epoca}... — MSE actual: ${mse.toFixed(4)}`;
  }

  calcularPruebaIndividual();
}

// Entrena el perceptrón con pausa visual por época
async function entrenarModelo(animar = true) {
  if (entrenando) return;
  entrenando = true;

  const gateSelect = document.getElementById('gateSelect');
  const trainBtn = document.getElementById('trainBtn');
  const compuerta = gateSelect ? gateSelect.value : 'AND';
  const datos = COMPUERTAS[compuerta] || COMPUERTAS.AND;

  if (trainBtn) {
    trainBtn.disabled = true;
    trainBtn.textContent = 'Entrenando...';
  }

  // Reiniciar a los valores iniciales de la semilla 42
  w1 = PESOS_INICIALES.w1;
  w2 = PESOS_INICIALES.w2;
  b = PESOS_INICIALES.b;

  let epocaConvergencia = 0;
  let mseFinal = 0;

  for (let epoca = 1; epoca <= MAX_EPOCAS; epoca++) {
    let sumaErroresCuadrados = 0;

    for (const fila of datos) {
      const z = w1 * fila.x1 + w2 * fila.x2 + b;
      const yHat = activacionEscalon(z);
      const error = fila.y - yHat;

      if (error !== 0) {
        w1 += TASA_APRENDIZAJE * error * fila.x1;
        w2 += TASA_APRENDIZAJE * error * fila.x2;
        b += TASA_APRENDIZAJE * error;
      }

      sumaErroresCuadrados += error * error;
    }

    const mseActual = sumaErroresCuadrados / datos.length;
    mseFinal = mseActual;

    if (mseActual === 0) {
      // El modelo ya no cometió errores en esta pasada; la convergencia ocurrió en la época previa
      epocaConvergencia = epoca - 1;
      break;
    }

    epocaConvergencia = epoca;

    if (animar) {
      actualizarInterfaz(datos, epoca, mseActual, false);
      await esperar(220);
    }
  }

  actualizarInterfaz(datos, epocaConvergencia, mseFinal, true);

  if (trainBtn) {
    trainBtn.disabled = false;
    trainBtn.textContent = 'Entrenar Modelo';
  }

  entrenando = false;
}

// Calcula la prueba individual (funciona tanto con <select> como con <input type="number">)
function calcularPruebaIndividual() {
  const inputX1 = document.getElementById('inputX1');
  const inputX2 = document.getElementById('inputX2');
  const manualOutput = document.getElementById('manualOutput');

  if (!inputX1 || !inputX2 || !manualOutput) return;

  const x1 = parseFloat(inputX1.value) || 0;
  const x2 = parseFloat(inputX2.value) || 0;
  const z = w1 * x1 + w2 * x2 + b;
  const yHat = activacionEscalon(z);

  manualOutput.textContent = `(${x1}, ${x2}) → z = ${formatearSigno(z)} → Salida ŷ = ${yHat}`;
}

document.addEventListener('DOMContentLoaded', () => {
  // 1. Eventos del simulador
  const trainBtn = document.getElementById('trainBtn');
  const gateSelect = document.getElementById('gateSelect');
  const inputX1 = document.getElementById('inputX1');
  const inputX2 = document.getElementById('inputX2');

  if (trainBtn) trainBtn.addEventListener('click', () => entrenarModelo(true));
  if (gateSelect) gateSelect.addEventListener('change', () => entrenarModelo(true));

  if (inputX1) {
    inputX1.addEventListener('change', calcularPruebaIndividual);
    inputX1.addEventListener('input', calcularPruebaIndividual);
  }
  if (inputX2) {
    inputX2.addEventListener('change', calcularPruebaIndividual);
    inputX2.addEventListener('input', calcularPruebaIndividual);
  }

  // Carga inicial instantánea al abrir la página
  entrenarModelo(false);

  // 2. Menú responsive en móviles
  const navToggle = document.getElementById('navToggle');
  const navLinks = document.getElementById('navLinks');

  if (navToggle && navLinks) {
    navToggle.addEventListener('click', () => {
      navLinks.classList.toggle('open');
      navLinks.classList.toggle('active');
    });

    navLinks.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', () => {
        navLinks.classList.remove('open', 'active');
      });
    });
  }

  // 3. Animación de aparición al hacer scroll (.reveal)
  const elementosReveal = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('visible', 'active');
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12 }
    );
    elementosReveal.forEach((el) => observer.observe(el));
  } else {
    elementosReveal.forEach((el) => el.classList.add('visible', 'active'));
  }
});