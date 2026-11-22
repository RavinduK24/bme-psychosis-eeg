"use strict";

const byId = id => document.getElementById(id);
const names = {
  gp_riemann_equal_v1: "50/50 Ensemble",
  riemann_lr: "Original Riemannian",
  gaussian_process: "Gaussian process",
  filter_bank_riemann_lr: "Filter-bank Riemannian",
  gnn: "Graph neural network"
};
const decimal = number => number.toFixed(3);
const percent = number => (100 * number).toFixed(1) + "%";
function tableRow(values) {
  const row = document.createElement("tr");
  values.forEach((value, index) => {
    const cell = document.createElement(index ? "td" : "th");
    if (!index) cell.scope = "row";
    cell.textContent = value;
    row.append(cell);
  });
  return row;
}

for (const model of study.performance) {
  const name = names[model.model];
  byId("matrix-model").add(new Option(name, model.model));
  const row = tableRow([
    name, decimal(model.development_auc), decimal(model.roc_auc),
    decimal(model.roc_auc_lower) + "–" + decimal(model.roc_auc_upper),
    percent(model.balanced_accuracy), percent(model.sensitivity), percent(model.specificity)
  ]);
  if (model.role === "primary") row.classList.add("primary");
  byId("metrics").append(row);
}

function renderMatrix() {
  const model = study.performance.find(item => item.model === byId("matrix-model").value);
  byId("matrix").replaceChildren(tableRow(["Control", model.tn, model.fp]),
    tableRow(["Psychosis", model.fn, model.tp]));
}

byId("matrix-model").addEventListener("change", renderMatrix);
renderMatrix();
