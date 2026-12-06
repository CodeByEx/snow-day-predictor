"use strict";

const SNOWFLAKE_INTERVAL_MS = 200;
const TYPING_SPEED_MS = 25;

let predictions = [];
let typingTimer = null;

document.addEventListener("DOMContentLoaded", () => {
    startSnowfall();
    initFaq();
    initPredictor();
});

/* ---------- Background snowfall ---------- */

function startSnowfall() {
    const container = document.querySelector(".snowfall");
    if (!container || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    setInterval(() => {
        const flake = document.createElement("div");
        const durationSeconds = Math.random() * 5 + 5;
        flake.className = "snow";
        flake.textContent = "\u2744";
        flake.style.left = `${Math.random() * 100}vw`;
        flake.style.fontSize = `${Math.random() * 1.5 + 0.5}rem`;
        flake.style.animationDuration = `${durationSeconds}s`;
        container.appendChild(flake);
        setTimeout(() => flake.remove(), durationSeconds * 1000);
    }, SNOWFLAKE_INTERVAL_MS);
}

/* ---------- FAQ accordion (about page) ---------- */

function initFaq() {
    const items = document.querySelectorAll(".faq-item");
    items.forEach((item) => {
        item.querySelector(".faq-question")?.addEventListener("click", () => {
            const willOpen = !item.classList.contains("active");
            items.forEach((other) => other.classList.remove("active"));
            item.classList.toggle("active", willOpen);
        });
    });
}

/* ---------- Predictions (home page) ---------- */

function initPredictor() {
    const predictButton = document.getElementById("predictButton");
    if (!predictButton) return;

    predictButton.addEventListener("click", loadPredictions);

    const infoButton = document.getElementById("infoButton");
    const explanation = document.getElementById("explanation");
    infoButton.addEventListener("click", () => {
        explanation.hidden = !explanation.hidden;
        infoButton.setAttribute("aria-expanded", String(!explanation.hidden));
    });

    document.getElementById("result").addEventListener("click", (event) => {
        const button = event.target.closest(".summary-button");
        if (button) showSummary(Number(button.dataset.index));
    });

    document.querySelector(".back-button").addEventListener("click", closeSummary);
    document.getElementById("summary-backdrop").addEventListener("click", (event) => {
        if (event.target === event.currentTarget) closeSummary();
    });
    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape") closeSummary();
    });
}

async function loadPredictions() {
    const loading = document.getElementById("loading");
    const result = document.getElementById("result");
    const predictButton = document.getElementById("predictButton");

    loading.hidden = false;
    predictButton.disabled = true;
    result.replaceChildren();

    try {
        const data = await postJson("/predict");
        predictions = data;
        const source = data[0]?.source === "ml" ? "Trained ML model" : "Rule-based estimate (model not trained)";
        result.replaceChildren(heading("Predictions"), ...data.map(renderPrediction), note(source));
    } catch (error) {
        result.replaceChildren(errorMessage(error.message));
    } finally {
        loading.hidden = true;
        predictButton.disabled = false;
    }
}

function renderPrediction(prediction, index) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "summary-button";
    button.dataset.index = String(index);

    const day = document.createElement("span");
    day.className = "day";
    day.textContent = prediction.day;

    const probability = document.createElement("span");
    probability.className = "probability";
    probability.textContent = prediction.probability === null ? "\u2014" : `${prediction.probability}%`;

    const label = document.createElement("span");
    label.className = "interpretation";
    label.textContent = prediction.interpretation;

    button.append(day, probability, label);
    return button;
}

async function showSummary(index) {
    const prediction = predictions[index];
    if (!prediction) return;

    const backdrop = document.getElementById("summary-backdrop");
    const text = document.getElementById("summary-text");
    document.getElementById("summary-title").textContent = `${prediction.day} Summary`;
    text.textContent = "Generating summary\u2026";
    document.getElementById("summary-factors").textContent = prediction.factors.length
        ? `Key factors: ${prediction.factors.join(", ")}`
        : "";
    backdrop.hidden = false;
    backdrop.querySelector(".back-button").focus();

    try {
        const { summary } = await postJson("/generate_summary", prediction);
        typeText(text, summary);
    } catch (error) {
        text.textContent = error.message;
    }
}

function closeSummary() {
    clearInterval(typingTimer);
    const backdrop = document.getElementById("summary-backdrop");
    if (backdrop) backdrop.hidden = true;
}

function typeText(element, text) {
    clearInterval(typingTimer);
    element.textContent = "";
    let i = 0;
    typingTimer = setInterval(() => {
        element.textContent += text[i++] ?? "";
        if (i >= text.length) clearInterval(typingTimer);
    }, TYPING_SPEED_MS);
}

/* ---------- Helpers ---------- */

async function postJson(url, body) {
    const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || "Something went wrong. Please try again.");
    return data;
}

function heading(text) {
    const h2 = document.createElement("h2");
    h2.textContent = text;
    return h2;
}

function note(text) {
    const p = document.createElement("p");
    p.className = "hint";
    p.textContent = text;
    return p;
}

function errorMessage(text) {
    const p = document.createElement("p");
    p.className = "error";
    p.setAttribute("role", "alert");
    p.textContent = text;
    return p;
}
