const apiUrlInput = document.querySelector("#api-url");
const healthButton = document.querySelector("#health-btn");
const healthDot = document.querySelector("#health-dot");
const textInput = document.querySelector("#text-input");
const charCount = document.querySelector("#char-count");
const predictButton = document.querySelector("#predict-btn");
const buttonText = document.querySelector("#btn-text");
const placeholder = document.querySelector("#placeholder");
const resultSection = document.querySelector("#result-section");
const resultBadge = document.querySelector("#result-badge");
const resultPct = document.querySelector("#result-pct");
const resultCaption = document.querySelector("#result-caption");
const errorBar = document.querySelector("#error-bar");
const sampleButtons = document.querySelectorAll("[data-sample]");

const SAMPLES = {
  human: `i think that schools should start later in the morning because students are always tired and cant focus in the first class. when i wake up at 6 am to go to school i feel sleepy all day and i dont understand anything the teacher says. if school started at 9 we would all be more awake and our grades would be better. also teachers would be less stressed because they wouldnt have to rush in the morning either.`,
  ai: `In today's rapidly evolving educational landscape, the question of school start times has emerged as a pivotal consideration for administrators and policymakers alike. Research consistently demonstrates that adolescent circadian rhythms are biologically shifted toward later sleep onset, a finding that underscores the importance of aligning institutional schedules with developmental science. Consequently, delaying the start of the school day represents a transformative, evidence-based intervention that fosters improved academic outcomes, enhanced student well-being, and a more holistic approach to learning.`,
};

function defaultApiUrl() {
  if (window.location.protocol === "http:" || window.location.protocol === "https:") {
    return window.location.origin;
  }
  return "http://127.0.0.1:8001";
}

function getApiUrl() {
  return apiUrlInput.value.trim().replace(/\/$/, "");
}

function showError(message) {
  errorBar.textContent = `Warning: ${message}`;
  errorBar.classList.remove("hidden");
}

function clearError() {
  errorBar.textContent = "";
  errorBar.classList.add("hidden");
}

function setDot(state) {
  healthDot.className = `dot dot--${state}`;
}

function setLoading(isLoading) {
  predictButton.disabled = isLoading;
  buttonText.textContent = isLoading ? "Analyzing..." : "Analyze Text";
}

async function checkHealth() {
  clearError();
  setDot("idle");

  const apiUrl = getApiUrl();
  if (!apiUrl) {
    showError("Enter the API URL first.");
    return;
  }

  try {
    const response = await fetch(`${apiUrl}/health`);
    setDot(response.ok ? "ok" : "error");
    if (!response.ok) {
      showError(`Server replied with status ${response.status}.`);
    }
  } catch {
    setDot("error");
    showError("Could not reach the server. Is the backend running?");
  }
}

async function predict() {
  clearError();

  const apiUrl = getApiUrl();
  const text = textInput.value.trim();

  if (!apiUrl) {
    showError("Enter the API URL first.");
    return;
  }

  if (!text) {
    showError("Please enter some text to analyze.");
    return;
  }

  if (text.length < 10) {
    showError("Text is too short. Enter at least 10 characters.");
    return;
  }

  setLoading(true);

  try {
    const response = await fetch(`${apiUrl}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || `Server error (${response.status}).`);
    }

    showResult(await response.json());
  } catch (error) {
    showError(error.message || "Something went wrong. Check the server and try again.");
  } finally {
    setLoading(false);
  }
}

function showResult(data) {
  const label = data.prediction || data.label;
  const confidence = Number(data.confidence);
  const isAI = label === "AI-generated";
  const aiPercent =
    typeof data.ai_probability === "number"
      ? data.ai_probability * 100
      : isAI
        ? confidence * 100
        : (1 - confidence) * 100;

  placeholder.classList.add("hidden");
  resultSection.classList.remove("hidden");

  resultBadge.textContent = isAI ? "AI-Generated" : "Human-Written";
  resultBadge.className = `result-badge ${isAI ? "ai" : "human"}`;
  resultPct.textContent = `${Math.max(0, Math.min(100, aiPercent)).toFixed(1)}%`;
  resultCaption.textContent = "chance of being AI-generated";

  resultSection.style.animation = "none";
  resultSection.offsetHeight;
  resultSection.style.animation = "";
}

function useSample(name) {
  const sample = SAMPLES[name];
  if (!sample) return;
  textInput.value = sample;
  charCount.textContent = `${sample.length} chars`;
  textInput.focus();
}

textInput.addEventListener("input", () => {
  charCount.textContent = `${textInput.value.length} chars`;
});

textInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && event.ctrlKey) {
    predict();
  }
});

sampleButtons.forEach((button) => {
  button.addEventListener("click", () => useSample(button.dataset.sample));
});

healthButton.addEventListener("click", checkHealth);
predictButton.addEventListener("click", predict);
apiUrlInput.addEventListener("change", () => {
  const value = getApiUrl();
  if (value) {
    localStorage.setItem("aiTextDetectorApiUrl", value);
  }
});

const savedApiUrl = localStorage.getItem("aiTextDetectorApiUrl");
if (savedApiUrl) {
  apiUrlInput.value = savedApiUrl;
} else {
  apiUrlInput.value = defaultApiUrl();
}

checkHealth();
