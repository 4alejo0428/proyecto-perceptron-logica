// =========================================================
// NeuroLogic • Programación (js/script.js)
// =========================================================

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

// Galería de gráficas intercambiables
const GALERIA_IMAGENES = [
  {
    src: 'recursos/imagenes/arquitectura_perceptron.png',
    alt: 'Arquitectura del Perceptrón Simple',
    caption: '<strong>Figura 1.</strong> Esquema estructural de entradas, pesos y salida del modelo implementado en Python.'
  },
  {
    src: 'recursos/imagenes/fronteras_decision.png',
    alt: 'Fronteras de decisión AND y OR',
    caption: '<strong>Figura 2.</strong> Fronteras de separación lineal obtenidas para las compuertas AND (época 9) y OR (época 5).'
  },
  {
    src: 'recursos/imagenes/convergencia_mse.png',
    alt: 'Convergencia del Error Cuadrático Medio',
    caption: '<strong>Figura 3.</strong> Evolución del Error Cuadrático Medio (MSE) por época durante el entrenamiento.'
  }
];

let w1 = PESOS_INICIALES.w1;
let w2 = PESOS_INICIALES.w2;
let b = PESOS_INICIALES.b;
let entrenando = false;

const esperar = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const formatearSigno = (num) => (num >= 0 ? `+${num.toFixed(4)}` : num.toFixed(4));
const activacionEscalon = (z) => (z >= 0 ? 1 : 0);

function actualizarInterfaz(epoca, mse, finalizado = true) {
  const paramsEl = document.getElementById('simParams');
  const statusEl = document.getElementById('simStatus');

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
      epocaConvergencia = epoca - 1;
      break;
    }

    epocaConvergencia = epoca;

    if (animar) {
      actualizarInterfaz(epoca, mseActual, false);
      await esperar(220);
    }
  }

  actualizarInterfaz(epocaConvergencia, mseFinal, true);

  if (btn = trainBtn) {
    btn.disabled = false;
    btn.textContent = 'Entrenar Modelo';
  }

  entrenando = false;
}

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
  // 1. Visor de cambio de imágenes
  const botonesImg = document.querySelectorAll('.img-switch-btn');
  const galleryImg = document.getElementById('galleryImage');
  const galleryCaption = document.getElementById('galleryCaption');

  botonesImg.forEach((boton) => {
    boton.addEventListener('click', () => {
      const idx = parseInt(boton.getAttribute('data-img'), 10);
      const item = GALERIA_IMAGENES[idx];
      if (!item || !galleryImg || !galleryCaption) return;

      galleryImg.src = item.src;
      galleryImg.alt = item.alt;
      galleryCaption.innerHTML = item.caption;

      botonesImg.forEach((b) => {
        b.classList.remove('btn-primary');
        b.classList.add('btn-outline');
      });
      boton.classList.remove('btn-outline');
      boton.classList.add('btn-primary');
    });
  });

  // 2. Simulador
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

  entrenarModelo(false);

  // 3. Menú móvil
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

  // 4. Animaciones de aparición (.reveal)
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

// =========================================================
// Cuadro para ejecutar código de Python (Pyodide, se descarga al primer uso)
// =========================================================
document.addEventListener('DOMContentLoaded', () => {
  const pyCodigo = document.getElementById('pyCodigo');
  if (!pyCodigo) return;

  const pyOriginal = document.getElementById('pyFuente').textContent.replace(/^\n/, '');
  const pySalida = document.getElementById('pySalida');
  const pyEstado = document.getElementById('pyEstado');
  const pyRun = document.getElementById('pyRun');
  const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';
  let pyodidePromesa = null;

  pyCodigo.value = pyOriginal;

  function cargarPyodide() {
    if (!pyodidePromesa) {
      pyodidePromesa = new Promise((resolve, reject) => {
        const tag = document.createElement('script');
        tag.src = PYODIDE_URL + 'pyodide.js';
        tag.onload = () => loadPyodide({ indexURL: PYODIDE_URL }).then(resolve, reject);
        tag.onerror = () => reject(new Error('No se pudo descargar Pyodide. Revisa tu conexión a internet.'));
        document.head.appendChild(tag);
      });
      pyodidePromesa.catch(() => { pyodidePromesa = null; });
    }
    return pyodidePromesa;
  }

  function escribirSalida(texto) {
    pySalida.textContent += texto + '\n';
    pySalida.scrollTop = pySalida.scrollHeight;
  }

  async function ejecutarPython() {
    pyRun.disabled = true;
    pySalida.textContent = '';
    try {
      pyEstado.textContent = 'Cargando Python...';
      const pyodide = await cargarPyodide();
      pyodide.setStdout({ batched: escribirSalida });
      pyodide.setStderr({ batched: escribirSalida });
      pyodide.runPython("import sys; sys.argv = ['perceptron.py']");
      pyEstado.textContent = 'Ejecutando...';
      const globales = pyodide.toPy({ __name__: '__main__' });
      try {
        pyodide.runPython(pyCodigo.value, { globals: globales });
      } finally {
        globales.destroy();
      }
      pyEstado.textContent = 'Ejecución terminada sin errores.';
    } catch (error) {
      escribirSalida(String(error.message || error));
      pyEstado.textContent = 'La ejecución terminó con un error (ver la salida).';
    } finally {
      pyRun.disabled = false;
    }
  }

  pyRun.addEventListener('click', ejecutarPython);
  document.getElementById('pyReset').addEventListener('click', () => {
    pyCodigo.value = pyOriginal;
    pyEstado.textContent = 'Código original restaurado.';
  });
  document.getElementById('pyClear').addEventListener('click', () => {
    pySalida.textContent = '';
  });
  pyCodigo.addEventListener('keydown', (e) => {
    if (e.key === 'Tab') {
      e.preventDefault();
      pyCodigo.setRangeText('    ', pyCodigo.selectionStart, pyCodigo.selectionEnd, 'end');
    } else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      if (!pyRun.disabled) ejecutarPython();
    }
  });
});
