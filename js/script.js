/* ============================================================================
   LÓGICA INTERACTIVA — PROYECTO PERCEPTRÓN Y COMPUERTAS LÓGICAS
   Implementación en JavaScript puro (sin frameworks)
   ============================================================================ */

document.addEventListener("DOMContentLoaded", () => {
  // 1. Menú móvil responsive
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");

  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      navLinks.classList.toggle("open");
    });

    navLinks.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => navLinks.classList.remove("open"));
    });
  }

  // 2. Animación suave de aparición al desplazarse (IntersectionObserver)
  const revealElements = document.querySelectorAll(".reveal");
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12 }
  );
  revealElements.forEach((el) => observer.observe(el));

  // 3. Simulador fiel del Perceptrón Clásico (idéntico a codigo/perceptron.py)
  const DATASETS = {
    AND: {
      entradas: [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
      ],
      esperadas: [0, 0, 0, 1],
    },
    OR: {
      entradas: [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
      ],
      esperadas: [0, 1, 1, 1],
    },
  };

  let modeloActual = {
    w1: 0.2394,
    w2: 0.1250,
    b: -0.3250,
    epocas: 9,
    mse: 0.0,
    compuerta: "AND",
  };

  function activacionEscalon(z) {
    return z >= 0 ? 1 : 0;
  }

  function entrenarPerceptronJS(compuerta, eta = 0.1, maxEpocas = 100) {
    const data = DATASETS[compuerta];
    // Mismos parámetros iniciales reproducibles que perceptron.py (semilla = 42)
    let w1 = 0.1394;
    let w2 = -0.475;
    let b = -0.225;
    let epocasEjecutadas = 0;
    let mse = 0;

    for (let epoca = 1; epoca <= maxEpocas; epoca++) {
      epocasEjecutadas = epoca;
      for (let i = 0; i < data.entradas.length; i++) {
        const [x1, x2] = data.entradas[i];
        const yEsp = data.esperadas[i];
        const z = w1 * x1 + w2 * x2 + b;
        const yPred = activacionEscalon(z);
        const error = yEsp - yPred;

        if (error !== 0) {
          w1 += eta * error * x1;
          w2 += eta * error * x2;
          b += eta * error;
        }
      }

      let sumaCuadrados = 0;
      for (let i = 0; i < data.entradas.length; i++) {
        const [x1, x2] = data.entradas[i];
        const yPred = activacionEscalon(w1 * x1 + w2 * x2 + b);
        sumaCuadrados += Math.pow(data.esperadas[i] - yPred, 2);
      }
      mse = sumaCuadrados / data.entradas.length;

      if (mse === 0) break;
    }

    modeloActual = {
      w1: Number(w1.toFixed(4)),
      w2: Number(w2.toFixed(4)),
      b: Number(b.toFixed(4)),
      epocas: epocasEjecutadas,
      mse: Number(mse.toFixed(4)),
      compuerta,
    };

    actualizarVistaSimulador();
  }

  function actualizarVistaSimulador() {
    const tbody = document.getElementById("simTableBody");
    const paramsEl = document.getElementById("simParams");
    const statusEl = document.getElementById("simStatus");
    if (!tbody || !paramsEl || !statusEl) return;

    const data = DATASETS[modeloActual.compuerta];
    tbody.innerHTML = "";

    data.entradas.forEach(([x1, x2], idx) => {
      const z = modeloActual.w1 * x1 + modeloActual.w2 * x2 + modeloActual.b;
      const yPred = activacionEscalon(z);
      const yEsp = data.esperadas[idx];
      const ok = yPred === yEsp;

      const row = document.createElement("tr");
      row.innerHTML = `
        <td>${x1}</td>
        <td>${x2}</td>
        <td>${z >= 0 ? "+" : ""}${z.toFixed(4)}</td>
        <td>${yEsp}</td>
        <td><strong>${yPred}</strong></td>
        <td class="status-ok">${ok ? "CORRECTO" : "ERROR"}</td>
      `;
      tbody.appendChild(row);
    });

    paramsEl.textContent = `w1 = ${modeloActual.w1 >= 0 ? "+" : ""}${modeloActual.w1.toFixed(4)}  |  w2 = ${modeloActual.w2 >= 0 ? "+" : ""}${modeloActual.w2.toFixed(4)}  |  b = ${modeloActual.b >= 0 ? "+" : ""}${modeloActual.b.toFixed(4)}`;
    statusEl.textContent = `Convergencia en época ${modeloActual.epocas} — MSE final: ${modeloActual.mse.toFixed(4)}`;
    evaluarEntradaManual();
  }

  function evaluarEntradaManual() {
    const selX1 = document.getElementById("inputX1");
    const selX2 = document.getElementById("inputX2");
    const outEl = document.getElementById("manualOutput");
    if (!selX1 || !selX2 || !outEl) return;

    const x1 = parseInt(selX1.value, 10);
    const x2 = parseInt(selX2.value, 10);
    const z = modeloActual.w1 * x1 + modeloActual.w2 * x2 + modeloActual.b;
    const yPred = activacionEscalon(z);
    outEl.textContent = `(${x1}, ${x2}) → z = ${z >= 0 ? "+" : ""}${z.toFixed(4)} → Salida ŷ = ${yPred}`;
  }

  const gateSelect = document.getElementById("gateSelect");
  const trainBtn = document.getElementById("trainBtn");
  const inputX1 = document.getElementById("inputX1");
  const inputX2 = document.getElementById("inputX2");

  if (gateSelect && trainBtn) {
    trainBtn.addEventListener("click", () => {
      entrenarPerceptronJS(gateSelect.value, 0.1, 100);
    });
    gateSelect.addEventListener("change", () => {
      entrenarPerceptronJS(gateSelect.value, 0.1, 100);
    });
  }

  if (inputX1 && inputX2) {
    inputX1.addEventListener("change", evaluarEntradaManual);
    inputX2.addEventListener("change", evaluarEntradaManual);
  }

  // Inicializar simulador con AND entrenado
  entrenarPerceptronJS("AND", 0.1, 100);

  // 4. Persistencia local de campos académicos editables
  const editableFields = document.querySelectorAll(".editable-value[data-field]");
  editableFields.forEach((field) => {
    const key = "perceptron_acad_" + field.dataset.field;
    const saved = localStorage.getItem(key);
    if (saved) {
      field.textContent = saved;
    }
    field.addEventListener("input", () => {
      localStorage.setItem(key, field.textContent.trim());
    });
  });

  const resetFieldsBtn = document.getElementById("resetFieldsBtn");
  if (resetFieldsBtn) {
    resetFieldsBtn.addEventListener("click", () => {
      editableFields.forEach((field) => {
        localStorage.removeItem("perceptron_acad_" + field.dataset.field);
        field.textContent = field.dataset.default;
      });
    });
  }
});
