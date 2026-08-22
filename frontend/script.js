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
    showError("Could not reach the server. Is uvicorn running?");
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
  const aiPercent = isAI ? confidence * 100 : (1 - confidence) * 100;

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

textInput.addEventListener("input", () => {
  charCount.textContent = `${textInput.value.length} chars`;
});

textInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && event.ctrlKey) {
    predict();
  }
});

healthButton.addEventListener("click", checkHealth);
predictButton.addEventListener("click", predict);
